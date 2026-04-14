import numpy as np


def get_returns(history):
    '''
        An array containing the proportation change at every time step for the stock
    '''
    # the neural net sees everything in terms of change proportions
    T = len(history)
    change_proportions = np.zeros(T)
    change_proportions[0]=1
    for t in range(1,T):
        # this point in time's price, divided by the last point in time's price
        change_proportions[t] = history[t] / history[t-1]
    # subtract 1, so that we only get the change
    change_proportions -= 1
    return change_proportions



# important thought: in the stock trading simulation, rewards are generally immediate: the stock is bought or sold, and then it goes up or down, we really don't care that much about future rewards
# therefore, it may be reasonable to have a low gamma value
# we would reasonably adjust it based on what time frame we are trading in 
gamma = 0.9
def monte_carlo_value(rewards):
    '''
        Calculate the value function at each point in time 
    '''
    T = len(rewards)
    values = np.zeros(T)
    for t in range(T):
        # calculate the sum 
        _sum = 0
        for k in range(t,T):
            _sum += (gamma ** (k-t)) * rewards[k]
        values[t] = _sum
    return values 