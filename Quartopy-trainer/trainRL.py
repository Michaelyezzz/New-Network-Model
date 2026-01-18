import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from bot.CNN_bot import Quarto_bot
from bot.random_bot import Quarto_bot as RandomBot
from models.CNN1 import QuartoCNN
from models.CNN_uncoupled import QuartoCNN as QuartoCNN_uncoupled
from quartopy import play_games 
from QuartoRL import gen_experience, run_contest, DQN_training_step
from tqdm.auto import tqdm
import os
import gc
import logging
import copy

# --- CONFIGURACIÓN DE LOGS ---
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

EXPERIMENT_ID = "OPCION_A_FINAL_V4"
OUTPUT_FOLDER = f"EXP_{EXPERIMENT_ID}"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Hiperparámetros Unificados (Aislamiento de Arquitectura)
EPOCHS, BATCH_SIZE = 3000, 256
MATCHES_PER_EPOCH = 100
STEPS_PER_EPOCH = 500
LR_START, LR_FINAL = 1e-4, 1e-5
GAMMA, TAU, MAX_GRAD_NORM = 0.99, 0.005, 1.0
EMA_ALPHA = 0.04 

class ResearchMetrics:
    def __init__(self, name):
        self.name = name
        self.losses, self.grad_norms = [], []
        self.wr_random, self.wr_random_ema = [], []
        self.wr_history, self.wr_history_ema = [], []
        self.q_place, self.q_select = [], []
        # Para guardar el mejor de cada bloque de 100
        self.block_best_wr = -1.0
        self.block_best_weights = None

    def _ema(self, series, val):
        if not series: return val
        return EMA_ALPHA * val + (1 - EMA_ALPHA) * series[-1]

    def record(self, loss, norm, wr_r, wr_h, qp, qs):
        self.losses.append(float(loss)); self.grad_norms.append(float(norm))
        self.wr_random.append(float(wr_r))
        self.wr_random_ema.append(self._ema(self.wr_random_ema, wr_r))
        self.wr_history.append(float(wr_h))
        self.wr_history_ema.append(self._ema(self.wr_history_ema, wr_h))
        self.q_place.append(float(qp)); self.q_select.append(float(qs))

def get_universal_win_rate(stats):
    if not stats: return 0.0
    w, d, l = 0, 0, 0
    def traverse(obj):
        nonlocal w, d, l
        if isinstance(obj, dict):
            if 'Player 1' in obj or 'Player 2' in obj or 'Tie' in obj:
                w += int(obj.get('Player 1', 0)); l += int(obj.get('Player 2', 0)); d += int(obj.get('Tie', 0))
            else:
                for v in obj.values(): traverse(v)
    traverse(stats)
    total = w + d + l
    return (w + 0.5 * d) / total if total > 0 else 0.0

CONFIGS = [
    {"name": "E1_Base_CNN", "arch": QuartoCNN},
    {"name": "E2_Uncoupled", "arch": QuartoCNN_uncoupled},
    {"name": "E3_EndGame_Uncoupled", "arch": QuartoCNN_uncoupled},
]

def init_research(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol, tar = cfg["arch"]().to(dev), cfg["arch"]().to(dev)
    tar.load_state_dict(pol.state_dict())
    rb = ReplayBuffer(storage=LazyTensorStorage(max_size=100000), sampler=SamplerWithoutReplacement())
    opt = optim.AdamW(pol.parameters(), lr=LR_START, amsgrad=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=LR_FINAL)
    return {"cfg": cfg, "pol": pol, "tar": tar, "rb": rb, "opt": opt, "sched": sched, "metrics": ResearchMetrics(cfg["name"]), "ckpts": []}

def run_epoch(state, ep):
    cfg, pol, tar, rb, opt, sched, metrics = state["cfg"], state["pol"], state["tar"], state["rb"], state["opt"], state["sched"], state["metrics"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Experiencia (Propagada + No CSV)
    p_train = Quarto_bot(model=pol, deterministic=False, temperature=2.0)
    n_states = round(2 + (14) * (ep / (EPOCHS - 1))) 
    exp = gen_experience(p1_bot=p_train, p2_bot=p_train, n_last_states=n_states, number_of_matches=MATCHES_PER_EPOCH, mode_2x2=True, REWARD_FUNCTION_TYPE="propagate")
    rb.extend(exp)

    # 2. Entrenamiento e independientes Schedulers
    pol.train()
    loss_val, norm_val = 0, 0
    for _ in range(STEPS_PER_EPOCH // BATCH_SIZE):
        batch = rb.sample(BATCH_SIZE)
        s_vals, e_vals = DQN_training_step(policy_net=pol, target_net=tar, exp_batch=batch, GAMMA=GAMMA)
        loss = nn.SmoothL1Loss()(s_vals, e_vals)
        opt.zero_grad(); loss.backward()
        norm_val = nn.utils.clip_grad_norm_(pol.parameters(), MAX_GRAD_NORM).item()
        opt.step()
        for p, t in zip(pol.parameters(), tar.parameters()): t.data.copy_(TAU*p.data + (1-TAU)*t.data)
        loss_val = loss.item()
    sched.step() 

    # 3. Evaluación vs Random
    pol.eval()
    p_eval = Quarto_bot(model=pol, deterministic=True, temperature=0.0)
    _, s_r = play_games(matches=30, player1=p_eval, player2=RandomBot(), mode_2x2=True, verbose=False, save_match=False)
    wr_r = get_universal_win_rate(s_r)

    # Rastrear mejor del bloque para snapshot de 100 épocas
    if wr_r >= metrics.block_best_wr:
        metrics.block_best_wr = wr_r
        metrics.block_best_weights = copy.deepcopy(pol.state_dict())

    # 4. Gestión de Historial (Liga)
    ckpt_path = os.path.join(OUTPUT_FOLDER, cfg["name"], f"model_ep{ep:04d}.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(pol.state_dict(), ckpt_path)
    state["ckpts"].append(ckpt_path)
    
    if len(state["ckpts"]) > 5:
        old_f = state["ckpts"].pop(0)
        try:
            if os.path.exists(old_f): os.remove(old_f)
        except Exception: pass

    wr_h = 0.5 
    if len(state["ckpts"]) > 1:
        res_h = run_contest(player=p_eval, rivals=state["ckpts"][:-1], rival_class=Quarto_bot, rival_options={'model_class': cfg["arch"]}, matches=10, mode_2x2=True, verbose=False)
        wr_h = get_universal_win_rate(res_h)

    # Q-Values
    with torch.no_grad():
        b_q = rb.sample(min(len(rb), 100))
        out = pol(b_q["state_board"].to(dev), b_q["state_piece"].to(dev))
        qp, qs = (out[0].max(1)[0].mean().item(), out[1].max(1)[0].mean().item()) if isinstance(out, tuple) else (out.max(1)[0].mean().item(), out.max(1)[0].mean().item())

    metrics.record(loss_val, norm_val, wr_r, wr_h, qp, qs)

    # 5. GUARDAR EL MEJOR DEL BLOQUE DE 100 ÉPOCAS
    if (ep + 1) % 100 == 0:
        if metrics.block_best_weights:
            block_id = (ep + 1) // 100
            best_p = os.path.join(OUTPUT_FOLDER, cfg["name"], f"BEST_BLOCK_{block_id:02d}_wr{metrics.block_best_wr:.2f}.pt")
            torch.save(metrics.block_best_weights, best_p)
            logger.info(f"Guardado mejor modelo del bloque {block_id} para {cfg['name']}")
        
        # Resetear récords para el siguiente bloque de 100
        metrics.block_best_wr = -1.0
        metrics.block_best_weights = None

def generate_visual_reports(exps_list):
    colors = ['#E63946', '#1D3557', '#2A9D8F']
    
    # 1. Win Rate Random (EMA + Scatter)
    plt.figure(figsize=(12, 6))
    for i, ex in enumerate(exps_list):
        m = ex["metrics"]
        x_vals = range(len(m.wr_random))
        plt.scatter(x_vals, m.wr_random, color=colors[i], alpha=0.1, s=10)
        plt.plot(x_vals, m.wr_random_ema, color=colors[i], label=f"{m.name} Trend", linewidth=2.5)
    plt.axhline(0.5, color='black', linestyle='--'); plt.title("Habilidad Absoluta vs RandomBot"); plt.legend(); plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(OUTPUT_FOLDER, "RESEARCH_WINRATE_RANDOM.png")); plt.close()

    # 2. Win Rate History (CORREGIDO: EMA + Scatter)
    plt.figure(figsize=(12, 6))
    for i, ex in enumerate(exps_list):
        m = ex["metrics"]
        x_vals = range(len(m.wr_history))
        plt.scatter(x_vals, m.wr_history, color=colors[i], alpha=0.1, s=10)
        plt.plot(x_vals, m.wr_history_ema, color=colors[i], label=f"{m.name} Liga", linewidth=2.5)
    plt.axhline(0.5, color='black', linestyle='--'); plt.title("Win Rate History (Progreso de Liga)"); plt.legend(); plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(OUTPUT_FOLDER, "RESEARCH_WINRATE_HISTORY.png")); plt.close()

    # 3. Technical Analysis (CON TÍTULOS Y ETIQUETAS)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18))
    for i, ex in enumerate(exps_list):
        m = ex["metrics"]
        ax1.plot(m.losses, color=colors[i], label=f"Loss {m.name}")
        ax2.plot(m.grad_norms, color=colors[i], alpha=0.6, label=f"Grad {m.name}")
        ax3.plot(m.q_place, color=colors[i], label=f"Q-Place {m.name}")
        ax3.plot(m.q_select, color=colors[i], linestyle='--', alpha=0.5, label=f"Q-Select {m.name}")
    
    ax1.set_title("DQN Training Loss"); ax1.set_ylabel("Loss Value"); ax1.legend(); ax1.grid(True, alpha=0.2)
    ax2.set_title("Gradient Norms (Salud de la Red)"); ax2.set_ylabel("Norm Value"); ax2.legend(); ax2.grid(True, alpha=0.2)
    ax3.set_title("Q-Values History (Place vs Select)"); ax3.set_ylabel("Mean Q-Value"); ax3.legend(); ax3.grid(True, alpha=0.2)
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_FOLDER, "TECHNICAL_ANALYSIS.png")); plt.close()

def main():
    exps = [init_research(c) for c in CONFIGS]
    try:
        for e in tqdm(range(EPOCHS), desc="Entrenando Quarto AI"):
            for ex in exps:
                try:
                    run_epoch(ex, e)
                except Exception as ex_err:
                    logger.error(f"Fallo en época {e}, red {ex['cfg']['name']}: {ex_err}")
                    continue
            
            if e == 0 or (e + 1) % 20 == 0:
                generate_visual_reports(exps)
            
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    except KeyboardInterrupt:
        generate_visual_reports(exps)

if __name__ == "__main__": main()

#NUEVAS ACTUALZIACIONES 
#OJOOOOOO
#REVISAAAAAAR