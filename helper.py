from numba import njit
import numpy as np
import glob
import os
import json

#returns index of the largest face that is smaller than 'card' 
@njit
def find_largest_smaller(board, card):
    largest_smaller_index = -1
    largest_smaller_value = -1
    for i in range(len(board)): 
        face = board[i,2]
        if face < card:
            if face > largest_smaller_value:
                largest_smaller_value = face
                largest_smaller_index = i
    return largest_smaller_index

@njit
def find_largest_smaller_column(board, card):
    largest_smaller_index = find_largest_smaller(board, card)

    if largest_smaller_index == -1:
        return 6
    
    return board[largest_smaller_index,1]

@njit
def find_smallest_bull_sum(board):
    smallest_index = -1
    smallest_value = 100
    for i in range(4):
        bull_sum = board[i,0]
        if bull_sum < smallest_value:
            smallest_value = bull_sum
            smallest_index = i
    return smallest_index

@njit
def max_pairwise_distances(hand: np.ndarray):
    dist_matrix = np.abs(hand[:, None] - hand[None, :])
    dist_sums = dist_matrix.sum(axis=1)
    maximum = np.max(dist_sums)
    return hand[dist_sums == maximum]

def build_lookup_table():
    lookup_table = np.zeros(105, dtype=np.int64)   # indices 0..104, ignore index 0
    for c in range(1, 105):
        if c == 55:
            lookup_table[c] = 7
        elif c % 11 == 0:
            lookup_table[c] = 5
        elif c % 10 == 0:
            lookup_table[c] = 3
        elif c % 5 == 0:
            lookup_table[c] = 2
        else:
            lookup_table[c] = 1
    return lookup_table

# Finds the number of the last saved simulation to initialize the counter for new simulations
# Assumes that this file is in the root directory (marked by the presence of nimmt.py)
def find_last_saved_simulation(budget: int):

    current_file_path = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file_path)

    if not os.path.exists(current_dir + "/nimmt.py"):
        raise AssertionError("The function that calculates simulation game_counter is not in the root directory.")

    PATH = "save_data/"

    if not os.path.isdir(PATH):
        os.mkdir(PATH)

    PATH_BUDGET = PATH + f"{budget}/"

    if not os.path.isdir(PATH_BUDGET):
        os.mkdir(PATH_BUDGET)

    existing_games = glob.glob(PATH_BUDGET+'*.npz')

    #Either the directory is freshly created or there were no games yet
    if existing_games == []:
        return PATH_BUDGET, 0, None

    def get_game_counter(file_path: str):
        return int(file_path.split('_')[-1].split('.')[0])

    game_counter = get_game_counter(max(existing_games, key=get_game_counter))

    with open(PATH_BUDGET + f'rng_{game_counter}.txt') as f:
        rng_state = f.readline()

    return PATH_BUDGET, game_counter, json.loads(rng_state)