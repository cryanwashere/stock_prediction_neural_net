import os
import sys
sys.path.append(os.getenv("BOT_PROJECT_DIR"))

from sliding_window_model import init_params, sliding_window_forward, lr
import jax 
import jax.nn
import jax.numpy as jnp
import numpy as np
from monte_carlo import get_returns, monte_carlo_value
import dataset



frame_dataset = dataset.TimeFrameDataset(os.path.join(os.getenv("BOT_PROJECT_DIR"),"strategies/sliding_window_neural_net/sliding_window_data.json"))

params = init_params()





def mse_loss(params, x, y):
    '''
    Give the MSE loss between the model output, and the expected Monte Carlo values 
    '''
    y_pred = sliding_window_forward(params, x)

    mse = ((y_pred - y) ** 2).mean()
    return mse

def crossentropy(y, y_pred):
    return -jnp.sum(y * y_pred, axis=-1).mean()

def ce_loss(params, x, y, compute_accuracy=False):
    '''
    Give the CE loss between the model output, and the digitized Monte Carlo values
    '''
    y_onehot = jax.nn.one_hot(y.astype(int), num_classes=100)
    y_pred = sliding_window_forward(params, x)
    # convert the logits to probabilities 
    y_pred_log = jax.nn.log_softmax(y_pred)
    
   # y_onehot = jax.nn.one_hot(y.astype(int), num_classes=y_pred.shape[-1])

    ce = crossentropy(y_onehot, y_pred_log)

    if compute_accuracy:
        predictions_indices = np.argmax(y_pred, axis=-1)

        accuracy = (np.squeeze(y) == predictions_indices).mean()
        return ce, accuracy

    return ce

#print(frame_dataset.train_frames[0], frame_dataset.train_labels[0])

initial_loss = ce_loss(params, frame_dataset.test_frames, frame_dataset.test_labels)
print(f"initial crossentropy loss: {initial_loss}")

loss = ce_loss

def train_step(train_frames, train_labels):
    loss_grad_fn = jax.value_and_grad(loss)
    train_loss, gradient = loss_grad_fn(params, train_frames, train_labels)
    for (key, value) in gradient.items():
        params[key] -= lr * value 
    return train_loss
    


def compute_test_loss():
    test_loss = loss(params, frame_dataset.test_frames, frame_dataset.test_labels)
    print(f"test loss: {test_loss:.6f}, {((initial_loss - test_loss)/initial_loss)*100:.2f}% improvement")
def compute_train_loss():
    train_loss = loss(params, frame_dataset.train_frames, frame_dataset.train_labels)
    print(f"train loss: {train_loss:.6f}, {((initial_loss - train_loss)/initial_loss)*100:.2f}% improvement")

def compute_digital_test_loss_and_accuracy():
   
    test_loss, digital_test_accuracy = ce_loss(params, frame_dataset.test_frames, frame_dataset.test_labels, compute_accuracy=True)
    
    print(f"test loss: {test_loss:.3f}, {((initial_loss - test_loss)/initial_loss)*100:.2f}% improvement")
    print(f"digital top1 test accuracy: {digital_test_accuracy*100:.2f}%")
    

def compute_binary_test_accuracy():
    # test how accurate the model predicts whether the price data is about to go up or down 
    predictions = sliding_window_forward(params, frame_dataset.test_frames)
    binary_preds = (predictions > 0).astype(int)
    binary_labels = (frame_dataset.test_labels > 0).astype(int)
    binary_test_accuracy = (binary_preds == binary_labels).mean()
    print(f"binary test accuracy: {binary_test_accuracy}")


# main training loop
for epoch in range(300):
    print(f"EPOCH {epoch}")
    rolling_train_loss = 0
    for batch in range(frame_dataset.batch_count):
        frames, labels = frame_dataset.get_batch(batch)
        

        if np.isnan(frames).any():
            print(f"detected frame with nan values")
            frames = np.nan_to_num(frames, nan=0.0) 
        
        step_loss = train_step(frames, labels)

        print(f"batch {batch}: {step_loss}")

        rolling_train_loss += step_loss
    train_loss = rolling_train_loss / frame_dataset.batch_count    
    print(f"train loss: {train_loss:.3f}, {((initial_loss - train_loss)/initial_loss)*100:.2f}% improvement")
    compute_digital_test_loss_and_accuracy()
