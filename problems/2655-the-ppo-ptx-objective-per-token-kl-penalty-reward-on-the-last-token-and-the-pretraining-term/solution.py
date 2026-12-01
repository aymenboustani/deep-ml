import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards: KL penalty at every token, the RM score on the last one."""
    score, logp_rl, logp_sft = map(np.asarray, (score, logp_rl, logp_sft))
    penalty = - beta * (logp_rl - logp_sft)
    penalty[-1] += score
    return penalty.round(6).tolist()


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    """KL-penalized reward term, pretraining log-likelihood term, and the combined objective."""
    def is_homegeneous(arr):
        return not any(len(a) != len(arr[0]) for a in arr)
    scores = np.array(scores)
    if all(is_homegeneous(arr) for arr in (logp_rl,logp_sft,pretrain_logp)):
        logp_rl, logp_sft,pretrain_logp = map(
            np.asarray, (logp_rl, logp_sft,pretrain_logp)
        )
    ep_ratios = [
        float(np.sum(np.asarray(rl_t) - np.asarray(sft_t))) for rl_t, sft_t in zip(logp_rl,logp_sft)
    ]
    log_ratio = np.array(ep_ratios)
    if isinstance(pretrain_logp,np.ndarray):
        ptx_term = pretrain_logp.mean()  
    else :
        if pretrain_logp:
            ptx_term = [sum(arr) for arr in pretrain_logp]
            ptx_term = sum(ptx_term) / len(ptx_term)
        else:
            ptx_term = 0.0
    rl_term = np.mean(scores - beta * log_ratio)
    objective = rl_term + gamma * ptx_term
    return {
        'mean_log_ratio': log_ratio.mean().round(4).item(),
        'rl_term': rl_term.round(4).item(),
        'ptx_term': ptx_term,
        'objective': objective.round(4).item()
    }


def rlhf_settings(iteration, n_episodes=256000):
    """InstructGPT's RLHF settings, with the warmed-up learning-rate scale for this iteration."""
    lr = np.round(0.1 + 0.9 * iteration / 10 if iteration <= 10 else 1.0, 10).item()
    return {
        'batch': 512,
        'minibatch': 64,
        'minibatches': 512 // 64,
        'inner_epochs': 1,
        'iterations': n_episodes // 512,
        'gradient_steps': n_episodes // 64,
        'beta': 0.02,
        'gamma': 27.8,
        'clip': 0.2,
        'ema_decay': 0.992,
        'pretrain_per_minibatch': 8 * 64,
        'pretrain_total': 8 * n_episodes,
        'lr_scale' : lr
    }


def ema_update(ema, params, decay=0.992):
    """One update of the exponential moving average of the weights."""
    ema, params = map(np.asarray, (ema,params))
    return (decay * ema + (1 - decay ) * params).round(6).tolist()
