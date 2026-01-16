import matplotlib
matplotlib.use('Agg') # Silencio visual absoluto: procesa en RAM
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
import numpy as np
import logging
import sys

# Configuración de logs académicos profesionales
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# ---- CONFIGURACIÓN MAESTRA V7 ----
EXPERIMENT_ID = "V7_FINAL_RESEARCH"
OUTPUT_FOLDER = f"EXP_{EXPERIMENT_ID}"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Hiperparámetros ajustados para estabilidad
EPOCHS, BATCH_SIZE = 3000, 256
MATCHES_PER_EPOCH = 150 
STEPS_PER_EPOCH = 750 
GAMMA, MAX_GRAD_NORM = 0.99, 1.0
EMA_ALPHA = 0.04 # Filtro ultra-suave para sombras estéticas

# ---------------- SISTEMA DE MÉTRICAS AVANZADO ----------------
class ResearchMetrics:
    def __init__(self, name):
        self.name = name
        self.losses, self.grad_norms = [], []
        self.wr_random, self.wr_random_ema = [], []
        self.wr_history, self.wr_history_ema = [], []
        self.q_place, self.q_select = [], []

    def _ema(self, series, val):
        if not series: return val
        # Fórmula de tendencia EMA: $$EMA_{t} = \alpha \cdot WR_{t} + (1 - \alpha) \cdot EMA_{t-1}$$
        return EMA_ALPHA * val + (1 - EMA_ALPHA) * series[-1]

    def record(self, loss, norm, wr_r, wr_h, qp, qs):
        self.losses.append(float(loss)); self.grad_norms.append(float(norm))
        self.wr_random.append(float(wr_r))
        self.wr_random_ema.append(self._ema(self.wr_random_ema, wr_r))
        self.wr_history.append(float(wr_h))
        self.wr_history_ema.append(self._ema(self.wr_history_ema, wr_h))
        self.q_place.append(float(qp)); self.q_select.append(float(qs))

# ---------------- LÓGICA DE GRAFICADO (SOMBRAS Y TENDENCIA) ----------------
def generate_visual_report(metrics_list, folder):
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
        colors = ['#E63946', '#1D3557', '#2A9D8F']

        def render_shadow_ax(ax, raw, ema, label, color, title):
            x = np.arange(1, len(raw) + 1)
            # Nube de dispersión (Representación de varianza por época)
            ax.scatter(x, raw, color=color, alpha=0.08, s=10, edgecolors='none')
            # Sombra de tendencia (Área de aprendizaje estocástico)
            ax.fill_between(x, ema, raw, color=color, alpha=0.03)
            # Línea maestra de tendencia
            ax.plot(x, ema, color=color, label=f"{label} (Trend)", linewidth=2.5)
            # Referencia de azar (0.5)
            ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.2, linewidth=1)
            
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.set_xlabel("Época de Entrenamiento"); ax.set_ylabel("Win Rate (%)")
            ax.set_ylim(-0.05, 1.05); ax.legend(loc='upper left', fontsize='small')

        # Reporte 1: Habilidad Absoluta vs RandomBot
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        for i, m in enumerate(metrics_list):
            if m.wr_random: render_shadow_ax(ax1, m.wr_random, m.wr_random_ema, m.name, colors[i], "Habilidad Absoluta (vs RandomBot)")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "RESEARCH_WINRATE_RANDOM.png")); plt.close()

        # Reporte 2: Progreso de Liga vs Historial
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        for i, m in enumerate(metrics_list):
            if m.wr_history: render_shadow_ax(ax2, m.wr_history, m.wr_history_ema, m.name, colors[i], "Progreso de Liga (vs Historial)")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "RESEARCH_WINRATE_HISTORY.png")); plt.close()

        # Reporte 3: Análisis Técnico de Convergencia
        fig3, (ax_l, ax_g, ax_q) = plt.subplots(3, 1, figsize=(12, 16))
        for i, m in enumerate(metrics_list):
            if not m.losses: continue
            x = range(1, len(m.losses) + 1)
            ax_l.plot(x, m.losses, color=colors[i], label=f"Loss {m.name}")
            ax_g.plot(x, m.grad_norms, color=colors[i], alpha=0.3)
            ax_q.plot(x, m.q_place, color=colors[i], label=f"Q-Place {m.name}")
            ax_q.plot(x, m.q_select, color=colors[i], linestyle=':', alpha=0.5)
        
        ax_l.set_title("Training Loss Stability"); ax_g.set_title("Gradient Norm Health"); ax_q.set_title("Q-Values: Attack vs Defense")
        for ax in [ax_l, ax_g, ax_q]: ax.legend(ncol=3, fontsize='x-small'); ax.set_xlabel("Epoch")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "TECHNICAL_ANALYSIS.png")); plt.close()

    except Exception as e: logger.error(f"Error visual: {e}")

# ------------ EXTRACCIÓN UNIVERSAL DE MÉTRICAS ------------
def get_universal_win_rate(stats):
    """Buscador recursivo para normalizar win rates de cualquier motor."""
    if not stats: return 0.0
    w, d, l = 0, 0, 0
    def traverse(obj):
        nonlocal w, d, l
        if isinstance(obj, dict):
            if 'Player 1' in obj or 'Player 2' in obj:
                w += int(obj.get('Player 1', 0)); l += int(obj.get('Player 2', 0)); d += int(obj.get('Tie', 0))
            elif 'wins' in obj or 'losses' in obj:
                w += int(obj.get('wins', 0)); l += int(obj.get('losses', 0)); d += int(obj.get('draws', 0))
            else:
                for v in obj.values(): traverse(v)
    traverse(stats)
    total = w + d + l
    return (w + 0.5 * d) / total if total > 0 else 0.0

# ------------ NÚCLEO DE ENTRENAMIENTO ------------
def init_research(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol, tar = cfg["arch"]().to(dev), cfg["arch"]().to(dev)
    tar.load_state_dict(pol.state_dict())
    rb = ReplayBuffer(storage=LazyTensorStorage(max_size=100000), sampler=SamplerWithoutReplacement())
    opt = optim.AdamW(pol.parameters(), lr=1e-4)
    return {"cfg": cfg, "pol": pol, "tar": tar, "rb": rb, "opt": opt, "metrics": ResearchMetrics(cfg["name"]), "ckpts": []}

def run_epoch(state, ep):
    cfg, pol, tar, rb, opt, metrics = state["cfg"], state["pol"], state["tar"], state["rb"], state["opt"], state["metrics"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Generación de Experiencia (Self-Play con Temperatura alta para exploración)
    p_train = Quarto_bot(model=pol, deterministic=False, temperature=2.0)
    n_states = round(2 + (cfg["n_last"] - 2) * (ep / 2999))
    rb.extend(gen_experience(p1_bot=p_train, p2_bot=p_train, n_last_states=n_states, number_of_matches=MATCHES_PER_EPOCH, mode_2x2=True))

    # 2. Paso de Optimización DQN
    for _ in range(STEPS_PER_EPOCH // BATCH_SIZE):
        batch = rb.sample(BATCH_SIZE)
        if batch.shape[0] < BATCH_SIZE: continue
        s_vals, e_vals = DQN_training_step(policy_net=pol, target_net=tar, exp_batch=batch, GAMMA=GAMMA)
        loss = nn.SmoothL1Loss()(s_vals, e_vals)
        opt.zero_grad(); loss.backward()
        gnorm = nn.utils.clip_grad_norm_(pol.parameters(), MAX_GRAD_NORM).item()
        opt.step()
        for p, t in zip(pol.parameters(), tar.parameters()): t.data.copy_(cfg["tau"]*p.data + (1-cfg["tau"])*t.data)

    # 3. EVALUACIÓN DETERMINISTA (Corrección para el Random Bot)
    pol.eval() # Desactiva ruidos de red (si existen)
    p_eval = Quarto_bot(model=pol, deterministic=True, temperature=0.0) # Modo experto determinista
    
    # vs Random
    _, s_r = play_games(matches=30, player1=p_eval, player2=RandomBot(), mode_2x2=True, verbose=False, save_match=False)
    wr_r = get_universal_win_rate(s_r)

    # Q-Values
    with torch.no_grad():
        b_q = rb.sample(min(len(rb), 100))
        out = pol(b_q["state_board"].to(dev), b_q["state_piece"].to(dev))
        qp, qs = (out[0].max(1)[0].mean().item(), out[1].max(1)[0].mean().item()) if isinstance(out, tuple) else (out.max(1)[0].mean().item(), out.max(1)[0].mean().item())

    # 4. Checkpoints y Liga
    path = os.path.join(OUTPUT_FOLDER, cfg["name"], f"model_ep{ep}.pt"); os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(pol.state_dict(), path); state["ckpts"].append(path)
    if len(state["ckpts"]) > 5:
        old = state["ckpts"].pop(0)
        if os.path.exists(old) and os.path.isfile(old): os.remove(old)

    wr_h = 0
    if len(state["ckpts"]) > 1:
        res = run_contest(player=p_eval, rivals=state["ckpts"][:-1], rival_class=Quarto_bot, rival_options={'model_class': cfg["arch"]}, matches=10, mode_2x2=True, verbose=False)
        wr_h = get_universal_win_rate(res)

    metrics.record(loss.item(), gnorm, wr_r, wr_h, qp, qs)
    pol.train()

# ---- MAIN EXECUTION ----
CONFIGS = [
    {"name": "E1_Base", "arch": QuartoCNN, "tau": 0.005, "n_last": 16},
    {"name": "E2_Uncoupled", "arch": QuartoCNN_uncoupled, "tau": 0.002, "n_last": 12},
    {"name": "E3_EndGame", "arch": QuartoCNN_uncoupled, "tau": 0.001, "n_last": 8},
]

def main():
    logger.info("== INICIANDO LABORATORIO V7: INVESTIGACIÓN FINAL ==")
    exps = [init_research(c) for c in CONFIGS]
    try:
        for e in tqdm(range(EPOCHS), desc="Entrenando Quarto AI"):
            for ex in exps: run_epoch(ex, e)
            generate_visual_report([ex["metrics"] for ex in exps], OUTPUT_FOLDER)
    except KeyboardInterrupt:
        logger.warning("\n[SISTEMA] Interrupción detectada. Guardando gráficas finales...")
        generate_visual_report([ex["metrics"] for ex in exps], OUTPUT_FOLDER)
        logger.info("Cierre de seguridad completado.")

if __name__ == "__main__": main()