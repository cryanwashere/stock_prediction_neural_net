'''

    Here is the code for getting the dataset for my sliding window neural network. This code attempts to perform the following tasks: 

    - Open up the data from all of the csv files containing price data from yfinance
    - Calculate the Monte Carlo values for all of time points in the files
    - Break the data down into a a series of windows that can be used for training and testing

'''





import os
import sys
sys.path.append(os.getenv("BOT_PROJECT_DIR"))
from visualization import VisualizationModule, VisualizationAxis, VisualizationGraph

from sliding_window_model import window_size
import monte_carlo
import pandas as pd
import numpy as np 
import json
import plotly.graph_objects as go
import h5py
from tqdm import tqdm



    


def preproccess_df(df):
    '''
        Given a dataframe, extract the price data, calculate the returns and the Monte Carlo Values
    '''

    


    close = df['Close'].to_numpy()
    volume = df['Volume'].to_numpy()
    # it could be helpful possibly to only look at the first few years of the company's existence, when the market was not as focused on the company
    close = close[:365 * 4]
    close_returns = monte_carlo.get_returns(close)
    # add 1 just in case there is a day with 0 shares exchanged
    # this will cause all of the numbers to become nan or +-inf
    log_volume = np.log(volume + 1)
    close_monte_carlo_values = monte_carlo.monte_carlo_value(close_returns)


    # this is for discretizing the monte carlo values

    # compute the bin edges
    interval = 0.005
    # compute bin edges
    bins = np.arange(-0.25, 0.25, interval)
    # digitize the values using bin edges
    indices = np.digitize(close_monte_carlo_values, bins) -1 # -1 to make it start from 1
    
    

    # visualize this 
    visualize = False
    if visualize: 
        axis = VisualizationAxis()
        axis.graphs.append(VisualizationGraph(
            traces = [go.Scatter(y=close, mode='lines')]
        ))
        axis.graphs.append(VisualizationGraph(
            traces = [go.Bar(y=close_returns)]
        ))
        axis.graphs.append(VisualizationGraph(
            traces = [go.Bar(y=close_monte_carlo_values)]
        ))
        vis = VisualizationModule()
        vis.axes.append(axis)
        vis.save("/root/algorithm_trading/visualization/saved_modules/monte_carlo.html")

    # calculate the input frames and corresponding monte carlo values here
    # this may be adjustable based on what we want the neural network to be able to see
    frames = []
    labels = []
    for t in range(0, len(close_returns) - window_size):
        close_returns_frame = close_returns[t:t+window_size]
        log_volume_frame = log_volume[t:t+window_size]

        combined_frame = np.concatenate([close_returns_frame, log_volume_frame])

        #monte_carlo_value = close_monte_carlo_values[t+window_size]

        label = [indices[t+window_size]]

        frames.append(combined_frame)
        labels.append(label)

    frames = np.array(frames)
    labels = np.array(labels)
    #print(f"labels.shape: {labels.shape}")

    return frames, labels

def extract_data():
    '''
        Extract the data into frames from the data that has been saved in the history archive
    '''

    # get all of the history files that have been saved
    history_files_dir = os.path.join(os.getenv("BOT_PROJECT_DIR"), "history_archive/1d_interval")
    history_files = os.listdir(history_files_dir)
    history_paths = [os.path.join(history_files_dir, file) for file in history_files]

    tickers = [filename.split(".")[0] for filename in history_files]

    #history_files = [
    #    "LNVGF.csv"
    #]


    initial_frames, initial_labels = preproccess_df(pd.read_csv(history_paths[0]))

    # create the h5 file that will store the dataset
    with h5py.File("dataset.h5", "w") as f: 
        f.create_dataset(
            "frames",
            data = initial_frames,
            maxshape = (None, initial_frames.shape[1]),
            chunks = True
        )

        f.create_dataset(
            "labels",
            data = initial_labels,
            maxshape = (None, initial_labels.shape[1]),
            chunks = True
        )

    
    with h5py.File("dataset.h5", "a") as f: 
        for i, path in enumerate(history_paths[1:]): 
            print(f"creating dataset for {tickers[i]}")
            # compute the time frames, and the labels from this csv file 

            df = pd.read_csv(path)
            # if for whatever reason the dataframe is empty, then just skip over it 
            if len(df) == 0:
                print(f"dataframe for: {tickers[i]} is empty.") 
                continue
            frames, labels = preproccess_df(df)

            frame_data = f['frames']
            old_size = frame_data.shape[0]
            new_size = frame_data.shape[0] + frames.shape[0]
            frame_data.resize((new_size, frame_data.shape[1]))

            frame_data[old_size:new_size] = frames

            label_data = f['labels']
            label_data.resize((new_size, labels.shape[1]))
            label_data[old_size:new_size] = labels

def shuffle():
    # open the h5 file, and get the number of points
    with h5py.File("dataset.h5", "a") as f: 
        frames = f['frames']
        labels = f['labels']
    
        n = frames.shape[0]
        print(f"shuffling {n} frames...")

        # Fisher-Yates shuffle - we swap the elements one by one, without opening the entire file
        for i in tqdm(range(n-1, 0, -1)):
            j = np.random.randint(0, i+1)

            if i != j:  # Only swap if different indices
                # Read both elements
                temp_frame_i = frames[i]
                temp_frame_j = frames[j]
                temp_label_i = labels[i]
                temp_label_j = labels[j]
                
                # Swap them
                frames[i] = temp_frame_j
                frames[j] = temp_frame_i
                labels[i] = temp_label_j
                labels[j] = temp_label_i




class TimeFrameDataset:
    def __init__(self, dataset_file: str, batch_size: int = 10000):
        print(f"opening time frame dataset...")
        self.batch_size = 2000
        # open the h5 file, and get the number of points
        with h5py.File("dataset.h5", "r") as f: 
            frames = f['frames']
            labels = f['labels']
            
            # create the test and label set
            self.test_frames = frames[:self.batch_size]
            self.test_labels = labels[:self.batch_size]


            self.num_train_frames = frames.shape[0] - self.batch_size

            print(f"available training frames: {self.num_train_frames}")
            
            self.batch_count = self.num_train_frames // self.batch_size

            print(f"training dataset has: {self.batch_count} batches")
    
    def get_batch(self, batch_i):
        # opens the batch from disk 
        with h5py.File("dataset.h5", "r") as f: 
            frames = f['frames']
            labels = f['labels']

            start_idx = batch_i * self.batch_size + self.batch_size
            end_idx = (batch_i + 1) * self.batch_size + self.batch_size

            batch_frames = frames[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]
        
        return batch_frames, batch_labels



    def __len__(self):
        return len(self.frames)

if __name__ == "__main__":
    command = sys.argv[1]

    if command == "extract":
        extract_data()
    elif command == "open":
        dataset = TimeFrameDataset("dataset.h5")
    elif command == "shuffle":
        shuffle()
    else:
        print(f"command not recognized")