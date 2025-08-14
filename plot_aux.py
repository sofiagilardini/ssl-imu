import matplotlib.pyplot as plt 
import aux as aux 
import seaborn as sns 
import os 
import numpy as np 
import pandas as pd

sns.set_style('darkgrid')

params = aux.getPlotParams()
plt.rcParams.update(params)


# global printing params
JOINT_NAMES = [
            "RKnee_X(flexion)", "RKnee_Y", "RKnee_Z",
            "RHFTBA_X(flexion)", "RHFTBA_Y", "RHFTBA_Z(inversion)"
        ]

JOINT_NAMES_PRINT = ["Knee Flexion (X)", "Knee Abduction (Y)" , "Knee Rotation (Z)", "Ankle Flexion (X)", "Ankle Abduction (Y)", "Ankle Rotation (Z)"]

RESULTS_DIR = './results'

ANALYSIS_PLOT_DIR = f'{RESULTS_DIR}/analysis_plots'

PERF_DIR_MAP = {
    'r2' : '$R^2$', 
    'mae' : 'MAE', 
    'rmse' : 'RMSE'
}

def plotTestSeq(target_seq, pred_seq, exp_id, user:int, results_dir=RESULTS_DIR):

    """
    Plot test sequence per user given an experiment ID (after finetuning)
    """

    exp_results_dir = getExpResultsDir(exp_id, results_dir)
    plot_dir = os.path.join(exp_results_dir, 'plots', 'TestSeq')
    raw_results_dir = os.path.join(exp_results_dir, 'raw')

    os.makedirs(exp_results_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(raw_results_dir, exist_ok=True)

    D_out = target_seq.shape[1]

    fig, axs = plt.subplots(D_out, 1, figsize=(12, 2*D_out), sharex=True)

    for j in range(D_out):
        axs[j].plot(target_seq[:, j], label="Ground Truth")
        axs[j].plot(pred_seq[:, j], linestyle='--', label="Pred")
        axs[j].set_ylabel(JOINT_NAMES_PRINT[j])  
            # axs[j].legend()
        axs[-1].set_xlabel("Time Step")
    fig.suptitle(f"User {user} | Test Sequence", fontsize=16)
    plt.tight_layout()

    seq_plot_path = os.path.join(plot_dir, f"user{user}_test_sequence.png")
    plt.legend(loc = 'upper right')
    plt.savefig(seq_plot_path)
    plt.close()


def saveRawTestSeq(target_seq, pred_seq, exp_id, user:int, results_dir=RESULTS_DIR):

    exp_results_dir = getExpResultsDir(exp_id, results_dir)

    raw_results_dir = os.path.join(exp_results_dir, 'raw')
    os.makedirs(raw_results_dir, exist_ok=True)

    np.save(os.path.join(raw_results_dir, f'user{user}_target_seq.npy'), target_seq)
    np.save(os.path.join(raw_results_dir, f'user{user}_pred_seq.npy'), pred_seq)


def getExpResultsDir(exp_id:str, results_dir=RESULTS_DIR): 

    exp_results_dir = os.path.join(results_dir, exp_id)

    return exp_results_dir


def saveRegStats(r2_scores, mae_scores, rmse_scores, columns, exp_id, results_dir, fortytwo): 

    if fortytwo: 
        exp_results_dir = getExpResultsDir(exp_id, results_dir=results_dir)
        stats_results_dir = os.path.join(exp_results_dir, 'stats')
        print("STATS RESULTS DIR", stats_results_dir)
        os.makedirs(stats_results_dir, exist_ok=True)
    else:
        stats_results_dir = results_dir

    r2_df = pd.DataFrame(r2_scores, columns=columns)
    mae_df = pd.DataFrame(mae_scores, columns=columns)
    rmse_df = pd.DataFrame(rmse_scores, columns=columns)
    
    r2_df.to_csv(os.path.join(stats_results_dir, f"r2_scores.csv"), index=False)
    mae_df.to_csv(os.path.join(stats_results_dir, f"mae_scores.csv"), index=False)
    rmse_df.to_csv(os.path.join(stats_results_dir, f"rmse_scores.csv"), index=False)


def plotRegStats(exp_id, results_dir):

    exp_results_dir = getExpResultsDir(exp_id, results_dir=results_dir)
    stats_results_dir = os.path.join(exp_results_dir, 'stats')
    os.makedirs(stats_results_dir, exist_ok=True)

    r2_df = pd.read_csv(os.path.join(stats_results_dir, f"r2_scores.csv"))
    mae_df = pd.read_csv(os.path.join(stats_results_dir, f"mae_scores.csv"))
    rmse_df = pd.read_csv(os.path.join(stats_results_dir, f"rmse_scores.csv"))

    plot_dir = os.path.join(exp_results_dir, 'plots', 'RegStats')
    os.makedirs(plot_dir, exist_ok=True)

    
    metrics = ['R$^2$', 'MAE', 'RMSE']
    dfs = [r2_df, mae_df, rmse_df]
    colors = ['tab:blue', 'tab:orange', 'tab:green']

    for idx, user in enumerate(r2_df['user']):

        user = int(user)

        user_fig_path = os.path.join(plot_dir, f'user{user}_regstats.png')
        sum_fig_path = os.path.join(plot_dir, f'summary_regstats.png')
        


        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(JOINT_NAMES))
        width = 0.2

        for i, (df, metric, color) in enumerate(zip(dfs, metrics, colors)):

            # get values for this user (row)

            row = df[df['user'] == user].iloc[0]
            vals = [row[j] for j in JOINT_NAMES]
            std = row['std'] if 'std' in row else None
            ax.bar(x + i*width - width, vals, width, label=metric, color=color)

        ax.set_xticks(x)
        ax.set_xticklabels(JOINT_NAMES_PRINT, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title(f"User {user}: R$^2$, MAE, RMSE, per joint")
        ax.legend()
        plt.tight_layout()
        plt.savefig(user_fig_path)
        plt.close()

    agg_r2 = r2_df[JOINT_NAMES].astype(float).agg(['mean', 'std'])
    agg_mae = mae_df[JOINT_NAMES].astype(float).agg(['mean', 'std'])
    agg_rmse = rmse_df[JOINT_NAMES].astype(float).agg(['mean', 'std'])

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(JOINT_NAMES_PRINT))
    width = 0.2

    for i, (agg, metric, color) in enumerate(zip([agg_r2, agg_mae, agg_rmse], metrics, colors)):
        means = agg.loc['mean'].values
        stds = agg.loc['std'].values
        ax.bar(x + i*width - width, means, width, label=metric, color=color, yerr=stds, capsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels(JOINT_NAMES_PRINT, rotation=30, ha='right')
    ax.set_ylabel('Score')
    ax.set_title('All Users: R², MAE, RMSE per Joint (mean ± std)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(sum_fig_path)
    plt.close()
    



def singleScoreExpComparison(perf_metric: str, *exp_ids: str):
    """
    Plot comparison of a single regression performance metric (e.g., 'r2', 'mae', 'rmse')
    across multiple experiments for each joint (mean ± std across users).

    # WITH PRETRAINING GOES FIRST TODO: MAKE FLEXIBLE 

    """
    assert len(exp_ids) >= 2, "Please provide at least two experiment IDs."

    FONT_SIZE = 14

    colors = plt.cm.tab10.colors  # Up to 10 distinct colors
    exp_colors = colors[:len(exp_ids)]

    legend_labels = ['Pretraining', 'No Pretraining']

    dfs = []
    for exp_id in exp_ids:
        stats_path = f'{RESULTS_DIR}/{exp_id}/stats/{perf_metric}_scores.csv'
        df = pd.read_csv(stats_path)
        dfs.append(df)

    # Aggregate mean ± std for each joint
    agg_stats = []
    for df in dfs:
        joint_means = df[JOINT_NAMES].astype(float).mean()
        joint_stds = df[JOINT_NAMES].astype(float).std()
        agg_stats.append((joint_means, joint_stds))

    # Plotting
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(JOINT_NAMES))
    width = 0.6 / len(exp_ids)  # bar width to fit all bars

    for i, (means, stds) in enumerate(agg_stats):
        ax.bar(x + i * width - width * (len(exp_ids) - 1) / 2, means, width,
               yerr=stds, capsize=5, label=legend_labels[i], color=exp_colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels(JOINT_NAMES_PRINT, rotation=30, ha='right', fontsize = FONT_SIZE)
    ax.tick_params(axis='y', labelsize=FONT_SIZE)
    ax.set_ylabel(PERF_DIR_MAP[perf_metric], fontsize = FONT_SIZE)
    ax.set_title(f'{PERF_DIR_MAP[perf_metric]} per Joint (Mean ± Std)')
    ax.legend(loc = 'lower right')
    plt.tight_layout()

    save_path = os.path.join(ANALYSIS_PLOT_DIR, f"{perf_metric}_exp_comparison.png")
    plt.savefig(save_path)
    plt.close()