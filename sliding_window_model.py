import jax
import jax.numpy as jnp 
import numpy
import numpy as np


window_size = 128


#lr = 0.01

#eta = 0.005
eta_1 = 0.1
hidden_dim = 256

use_bias = False


def init_params( eta = 0.1):
    return {
        'w0' : np.random.randn(window_size * 2, hidden_dim)* eta,
        'w1' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w2' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w3' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w4' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w5' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w6' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'w7' : np.random.randn(hidden_dim, hidden_dim) * eta,
        'wf' : np.random.randn(hidden_dim, 100) * eta,

        #'b0' : np.random.randn(hidden_dim) * eta_1, 
        #'b1' : np.random.randn(hidden_dim) * eta_1,
        #'b2' : np.random.randn(hidden_dim) * eta_1,
        #'b3' : np.random.randn(hidden_dim) * eta_1,
        #'b4' : np.random.randn(hidden_dim) * eta_1,
        #'b5' : np.random.randn(hidden_dim) * eta_1,
        #'b6' : np.random.randn(hidden_dim) * eta_1,
        #'b7' : np.random.randn(hidden_dim) * eta_1,
        #'bf' : np.random.randn(100) * eta_1,
    }

def ReLU(x):
    return jnp.maximum(0,x)


def sliding_window_forward(param, x):
    #print(f"input norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w0'])
    #print(f"layer 1 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w1'])
    #print(f"layer 2 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w2'])
    #print(f"layer 3 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w3'])
    #print(f"layer 4 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w4'])
    #print(f"layer 5 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w5'])
    x = ReLU(x @ param['w6'])
    x = ReLU(x @ param['w7'])

    # I don't use ReLU here, because sometimes the model needs to give negative outputs (when it is a bad time to buy)
    x = x @ param['wf']
    
    
    return x


'''
def sliding_window_forward(param, x):
    #print(f"input norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w0'] + param['b0'])
    #print(f"layer 1 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w1'] + param['b1'])
    #print(f"layer 2 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w2'] + param['b2'])
    #print(f"layer 3 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w3'] + param['b3'])
    #print(f"layer 4 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w4'] + param['b4'])
    #print(f"layer 5 output norm: {np.linalg.norm(x)}")
    x = ReLU(x @ param['w5'] + param['b5'])
    x = ReLU(x @ param['w6'] + param['b6'])
    x = ReLU(x @ param['w7'] + param['b7'])

    # I don't use ReLU here, because sometimes the model needs to give negative outputs (when it is a bad time to buy)
    x = x @ param['wf'] + param['bf']
    
    
    return x
'''