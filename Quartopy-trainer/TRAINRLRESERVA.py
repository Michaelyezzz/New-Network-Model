from utils.logger import logger

logger.info("Starting. Importing...")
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

# --- Imports Correctos ---
from quartopy import play_games 
from QuartoRL import (
    gen_experience,
    run_contest,
    DQN_training_step,
)
# -----------------------

from tqdm.auto import tqdm
import pprint
import pickle
from colorama import init, Fore, Style
import os
import json
import numpy as np

# ---- PARAMS GLOBALES ----
logger.info("Imports done.")

EXPERIMENT_ID = "COMPARISON_FINAL_FIXED_V2"
OUTPUT_FOLDER = f"RESULTS_{EXPERIMENT_ID}"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Hiperparámetros base
mode_2x2 = True
RIVALS_IN_TOURNAMENT = 100
N_MATCHES_EVAL = 50 
EPOCHS = 3000          
MATCHES_PER_EPOCH = 300 
STEPS_PER_EPOCH = 10 * MATCHES_PER_EPOCH
REPLAY_SIZE = 100 * STEPS_PER_EPOCH
N_LAST_STATES_INIT: int = 2
N_LAST_STATES_FINAL: int = 16

# Configuración de Temperatura (Annealing)
TEMPERATURE_INITIAL = 2.0  
TEMPERATURE_FINAL = 0.1    
TEMPERATURE_DECAY_EPOCHS = EPOCHS * 0.8

def get_current_temperature(epoch: int) -> float:
    if epoch >= TEMPERATURE_DECAY_EPOCHS:
        return TEMPERATURE_FINAL
    return TEMPERATURE_INITIAL - (TEMPERATURE_INITIAL - TEMPERATURE_FINAL) * (epoch / TEMPERATURE_DECAY_EPOCHS)

MAX_GRAD_NORM = 1.0
TAU = 0.01

# ---------------- MÉTRICAS AVANZADAS ----------------
class TrainingMetrics:
    def __init__(self, name):
        self.name = name
        self.losses = []
        self.win_rates = []
        self.grad_norms = []
        self.temperatures = []
        self.q_place_mean = []
        self.q_select_mean = []
        
    def add_epoch_metrics(self, loss, win_rate, grad_norm, temperature, q_place, q_select):
        self.losses.append(loss)
        self.win_rates.append(win_rate)
        self.grad_norms.append(grad_norm)
        self.temperatures.append(temperature)
        self.q_place_mean.append(q_place if q_place is not None else 0.0)
        self.q_select_mean.append(q_select if q_select is not None else 0.0)

# ---------------- LÓGICA DE GRAFICADO CORREGIDA ----------------
def plot_comparative_metrics(experiments_metrics: list[TrainingMetrics], output_folder: str):
    try:
        # Estilo limpio
        available_styles = plt.style.available
        if 'seaborn-v0_8-darkgrid' in available_styles:
            plt.style.use('seaborn-v0_8-darkgrid')
        elif 'ggplot' in available_styles:
            plt.style.use('ggplot')
            
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(24, 15), dpi=100)
        fig.suptitle(f'Deep Q-Learning Training Analysis ({len(experiments_metrics)} Configs)', fontsize=20, weight='bold')
        
        colors = ['#E63946', '#457B9D', '#2A9D8F', '#F4A261', '#9B5DE5'] 
        markers = ['o', 's', '^', 'D', 'v'] 
        
        has_data = False
        for idx, metrics in enumerate(experiments_metrics):
            if not metrics.losses: continue
            has_data = True
            epochs = range(1, len(metrics.losses) + 1)
            c = colors[idx % len(colors)]
            m = markers[idx % len(markers)]
            label = metrics.name
            
            # Parametros de linea SIN 'linewidth' para evitar conflictos si se define abajo
            common_kws = {'markersize': 5, 'markevery': max(1, len(epochs)//10)}

            # 1. Loss
            ax1.plot(epochs, metrics.losses, label=label, color=c, marker=m, linewidth=2, alpha=0.9, **common_kws)
            
            # 2. Win Rate (Aquí estaba el error antes)
            ax2.plot(epochs, metrics.win_rates, label=label, color=c, marker=m, linewidth=2.5, alpha=0.9, **common_kws)
            
            # 3. Gradient Norm
            ax3.plot(epochs, metrics.grad_norms, label=label, color=c, linestyle='--', linewidth=1.5, alpha=0.7, **common_kws)
            
            # 4. Q-Values (Place vs Select)
            ax4.plot(epochs, metrics.q_place_mean, label=f"Q-Place ({label})", color=c, linestyle='-', linewidth=2, alpha=0.9)
            ax4.plot(epochs, metrics.q_select_mean, label=f"Q-Select ({label})", color=c, linestyle=':', linewidth=2, alpha=0.8)

        if not has_data:
            plt.close()
            return

        # Configuración de ejes
        for ax in [ax1, ax2, ax3, ax4]:
            ax.tick_params(axis='both', which='major', labelsize=10)
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend(loc='upper left', fontsize=9, frameon=True, fancybox=True, framealpha=0.9)

        # Títulos limpios
        ax1.set_title('Training Loss (SmoothL1)', fontsize=14, weight='bold')
        ax1.set_xlabel('Epoch', fontsize=11); ax1.set_ylabel('Loss', fontsize=11)
        
        ax2.set_title('Win Rate vs Previous Models', fontsize=14, weight='bold')
        ax2.set_xlabel('Epoch', fontsize=11); ax2.set_ylabel('Win Rate (0.0 - 1.0)', fontsize=11)
        ax2.set_ylim(-0.05, 1.05) 
        
        ax3.set_title('Gradient Norm (Stability)', fontsize=14, weight='bold')
        ax3.set_xlabel('Epoch', fontsize=11); ax3.set_ylabel('Norm', fontsize=11)
        
        ax4.set_title('Q-Values: Attack (Place) vs Defense (Select)', fontsize=14, weight='bold')
        ax4.set_xlabel('Epoch', fontsize=11); ax4.set_ylabel('Avg Q-Value', fontsize=11)
        ax4.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, fontsize=9)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        out_path = os.path.join(output_folder, "FINAL_METRICS_REPORT.png")
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Gráfica generada exitosamente: {out_path}")
        
    except Exception as e:
        logger.error(f"Error generando gráfica: {e}")
        import traceback
        traceback.print_exc()

# ---------------- CÁLCULO DE WIN RATE ROBUSTO ----------------
def compute_win_rate_from_contest(contest_results):
    def _to_float(x):
        try: return float(x)
        except: return None

    if contest_results is None: return 0.0
    if isinstance(contest_results, (int, float)): return float(contest_results)
    
    if isinstance(contest_results, dict):
        for k in ["vs_prev_winrate", "vs_prev_wr", "vs_prev_win_rate"]:
            if k in contest_results:
                v = _to_float(contest_results[k])
                if v is not None: return v

    valid_winrates = []

    def collect(obj):
        if isinstance(obj, dict):
            found_local = False
            for k in ["win_rate", "winrate", "wr", "mean_win_rate"]:
                if k in obj:
                    val = _to_float(obj[k])
                    if val is not None:
                        valid_winrates.append(val)
                        found_local = True
            
            if not found_local and 'wins' in obj and 'losses' in obj:
                w = _to_float(obj['wins'])
                l = _to_float(obj['losses'])
                d = _to_float(obj.get('draws', 0)) or 0.0
                
                if w is not None and l is not None:
                    total = w + l + d
                    if total > 0:
                        valid_winrates.append(w / total)
                        found_local = True
            
            if not found_local:
                for v in obj.values():
                    collect(v)

        elif isinstance(obj, (list, tuple)):
            for elem in obj:
                collect(elem)

    collect(contest_results)

    if valid_winrates:
        return float(np.mean(valid_winrates))
    
    return 0.0

# ------------- CONFIGURACIONES -------------
HYPERPARAM_CONFIGS = [
    {
        "name": "BS_256_LR_1e-4", 
        "BATCH_SIZE": 256,
        "LR": 1e-4,
        "GAMMA": 0.99,
    },
    {
        "name": "BS_128_LR_5e-5",
        "BATCH_SIZE": 128,
        "LR": 5e-5,
        "GAMMA": 0.995,
    },
    {
        "name": "BS_512_LR_2e-4",
        "BATCH_SIZE": 512,
        "LR": 2e-4,
        "GAMMA": 0.98,
    },
]

# ------------ INICIALIZAR EXPERIMENTO ------------
def init_experiment(cfg: dict):
    name = cfg["name"]
    exp_dir = os.path.join(OUTPUT_FOLDER, name)
    os.makedirs(exp_dir, exist_ok=True)

    BATCH_SIZE = cfg["BATCH_SIZE"]
    LR = cfg["LR"]
    
    torch.manual_seed(42)

    policy_net = QuartoCNN()
    target_net = QuartoCNN()
    target_net.load_state_dict(policy_net.state_dict())
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_net.to(device)
    target_net.to(device)

    def checkpoint_path_generator(epoch: int):
        return os.path.join(exp_dir, f"model_ep{epoch:04d}.pt")

    first_ckpt = checkpoint_path_generator(0)
    torch.save(policy_net.state_dict(), first_ckpt)
    checkpoints_files = [first_ckpt]

    ITER_PER_EPOCH = STEPS_PER_EPOCH // BATCH_SIZE
    N_BATCHS_2_UPDATE_TARGET = max(1, ITER_PER_EPOCH // 3)

    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=REPLAY_SIZE),
        sampler=SamplerWithoutReplacement(),
    )

    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-6)
    loss_fcn = nn.SmoothL1Loss()
    
    metrics = TrainingMetrics(name)

    logger.info(f"Experimento '{name}' inicializado.")

    return {
        "cfg": cfg,
        "policy_net": policy_net,
        "target_net": target_net,
        "checkpoint_path_generator": checkpoint_path_generator,
        "checkpoints_files": checkpoints_files,
        "ITER_PER_EPOCH": ITER_PER_EPOCH,
        "N_BATCHS_2_UPDATE_TARGET": N_BATCHS_2_UPDATE_TARGET,
        "replay_buffer": replay_buffer,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "loss_fcn": loss_fcn,
        "metrics": metrics,
    }

def get_separated_q_values(policy_net, exp_batch):
    policy_net.eval()
    with torch.no_grad():
        pred_board_place, pred_piece = policy_net(
            exp_batch["state_board"], exp_batch["state_piece"]
        )
        valid_place_mask = exp_batch["action_place"] != -1
        valid_select_mask = exp_batch["action_sel"] != -1
        
        q_place_vals = pred_board_place.max(dim=1).values[valid_place_mask]
        q_select_vals = pred_piece.max(dim=1).values[valid_select_mask]
        
        mean_place = q_place_vals.mean().item() if len(q_place_vals) > 0 else 0.0
        mean_select = q_select_vals.mean().item() if len(q_select_vals) > 0 else 0.0
        
    policy_net.train()
    return mean_place, mean_select

# ------------ ENTRENAR UNA ÉPOCA ------------
def train_one_epoch(exp_state: dict, epoch_index: int):
    cfg = exp_state["cfg"]
    policy_net = exp_state["policy_net"]
    target_net = exp_state["target_net"]
    replay_buffer = exp_state["replay_buffer"]
    optimizer = exp_state["optimizer"]
    loss_fcn = exp_state["loss_fcn"]
    metrics = exp_state["metrics"]
    
    BATCH_SIZE = cfg["BATCH_SIZE"]
    GAMMA = cfg["GAMMA"]

    current_temp = get_current_temperature(epoch_index)

    # 1. Generar Experiencia
    p1 = Quarto_bot(model=policy_net, deterministic=False, temperature=current_temp)
    p2 = Quarto_bot(model=policy_net, deterministic=False, temperature=current_temp)
    
    n_last_states = round(N_LAST_STATES_INIT + (N_LAST_STATES_FINAL - N_LAST_STATES_INIT) * (epoch_index / (EPOCHS - 1)))

    exp = gen_experience(
        p1_bot=p1, p2_bot=p2, n_last_states=n_last_states,
        number_of_matches=MATCHES_PER_EPOCH, mode_2x2=mode_2x2,
        PROGRESS_MESSAGE=f"{Fore.CYAN}[{cfg['name']}] Gen Exp Epoch {epoch_index+1}{Style.RESET_ALL}",
    )
    replay_buffer.extend(exp)

    # 2. Entrenar
    epoch_losses = []
    epoch_grad_norms = []
    epoch_q_place = []
    epoch_q_select = []

    for i in range(exp_state["ITER_PER_EPOCH"]):
        exp_batch = replay_buffer.sample(BATCH_SIZE)
        if exp_batch.shape[0] < BATCH_SIZE: continue

        state_action_values, expected_state_action_values = DQN_training_step(
            policy_net=policy_net, target_net=target_net,
            exp_batch=exp_batch, GAMMA=GAMMA
        )
        
        loss = loss_fcn(state_action_values, expected_state_action_values)
        
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy_net.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        
        epoch_losses.append(loss.item())
        epoch_grad_norms.append(norm.item())

        if i == exp_state["ITER_PER_EPOCH"] - 1:
             qp, qs = get_separated_q_values(policy_net, exp_batch)
             epoch_q_place.append(qp)
             epoch_q_select.append(qs)

        if i % exp_state["N_BATCHS_2_UPDATE_TARGET"] == 0:
            target_net_state = target_net.state_dict()
            policy_net_state = policy_net.state_dict()
            for k in policy_net_state:
                target_net_state[k] = policy_net_state[k] * TAU + target_net_state[k] * (1 - TAU)
            target_net.load_state_dict(target_net_state)

    if len(epoch_losses) > 0:
        exp_state["scheduler"].step()
    else:
        logger.warning(f"[{cfg['name']}] Epoch {epoch_index+1}: Buffer insuficiente.")
        return

    # 3. Guardar Checkpoint
    ckpt_path = exp_state["checkpoint_path_generator"](epoch_index + 1)
    torch.save(policy_net.state_dict(), ckpt_path)
    exp_state["checkpoints_files"].append(ckpt_path)

    # 4. Evaluación
    p1.DETERMINISTIC = True
    p1.TEMPERATURE = 0 
    
    rivals_paths = exp_state["checkpoints_files"][:-1]
    
    if len(rivals_paths) == 0:
        rand_bot = RandomBot()
        matches_data, stats = play_games(
            matches=N_MATCHES_EVAL, player1=p1, player2=rand_bot, 
            verbose=False, save_match=False, mode_2x2=mode_2x2,
            PROGRESS_MESSAGE=f"{Fore.MAGENTA}[{cfg['name']}] Eval vs Random {epoch_index+1}{Style.RESET_ALL}"
        )
        contest_results = stats
    else:
        if len(rivals_paths) > 5: rivals_paths = rivals_paths[-5:] 
        contest_results = run_contest(
            player=p1, rivals=rivals_paths, rival_class=Quarto_bot,
            matches=N_MATCHES_EVAL, verbose=False, mode_2x2=mode_2x2,
            PROGRESS_MESSAGE=f"{Fore.MAGENTA}[{cfg['name']}] Eval Epoch {epoch_index+1}{Style.RESET_ALL}",
        )
    
    win_rate = compute_win_rate_from_contest(contest_results)

    avg_loss = np.mean(epoch_losses) if epoch_losses else 0
    avg_norm = np.mean(epoch_grad_norms) if epoch_grad_norms else 0
    q_place_avg = np.mean(epoch_q_place) if epoch_q_place else 0
    q_select_avg = np.mean(epoch_q_select) if epoch_q_select else 0
    
    metrics.add_epoch_metrics(
        loss=avg_loss,
        win_rate=win_rate,
        grad_norm=avg_norm,
        temperature=current_temp,
        q_place=q_place_avg,
        q_select=q_select_avg
    )

# -------------------- MAIN --------------------
def main():
    init(autoreset=True)
    
    experiments = [init_experiment(cfg) for cfg in HYPERPARAM_CONFIGS]
    
    logger.info("Starting interleaved training (Aesthetic + Fixed Legend + Debugged)...")

    try:
        for e in tqdm(range(EPOCHS), desc="Epochs (Global)", position=0):
            for exp in experiments:
                train_one_epoch(exp, e)
            
            if (e + 1) % 1 == 0:
                plot_comparative_metrics([exp["metrics"] for exp in experiments], OUTPUT_FOLDER)
                
    except KeyboardInterrupt:
        logger.warning("Interrumpido. Graficando...")
        plot_comparative_metrics([exp["metrics"] for exp in experiments], OUTPUT_FOLDER)
    
    logger.info("Finalizado.")
    plt.show()

if __name__ == "__main__":
    main()