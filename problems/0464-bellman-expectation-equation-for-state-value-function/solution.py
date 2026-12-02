import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    """
    Compute the state-value function V^pi for a given policy using
    the Bellman expectation equation.
    
    Args:
        P: Transition probabilities, shape (num_states, num_actions, num_states)
        R: Rewards, shape (num_states, num_actions, num_states)
        policy: Stochastic policy, shape (num_states, num_actions)
        gamma: Discount factor
    
    Returns:
        State-value function as numpy array of shape (num_states,)
    """
    P_pi = np.einsum("sa,sak->sk", policy, P)
    r_pi = np.einsum("sa,sak,sak->s", policy, P,R)

    S = P.shape[0]
    I = np.eye(S)
    V_pi = np.linalg.solve(I- gamma * P_pi, r_pi)
    return V_pi