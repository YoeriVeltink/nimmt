from numba import njit
from helper import find_largest_smaller, find_largest_smaller_column, max_pairwise_distances
import numpy as np

#Some pretty bad heuristics
@njit
def heuristic_lowest(hand):        
    return (hand == np.min(hand)).astype(np.int64)

@njit
def heuristic_closeness(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if ((board[:,2] < hand[i]) & (board[:,2] + 5 > hand[i])).sum():
            conditions[i] = 1
    return conditions

@njit
def heuristic_safe(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if find_largest_smaller_column(board, hand[i]) <= 2:
            conditions[i] = 1
    return conditions

@njit
def heuristic_isolated(hand):
    conditions = np.zeros_like(hand)
    max_distance_cards = max_pairwise_distances(hand)
    for i in range(len(hand)):
        if hand[i] in max_distance_cards:
            conditions[i] = 1
    return conditions

# Is supposed to encourage placing cards, That are still safe when the target row is taken by opponent
@njit
def heuristic_robust_against_take(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        ls_idx = find_largest_smaller(board, hand[i])
        if ls_idx == -1:
            continue

        rows_to_keep = np.ones(len(board), dtype=np.bool)
        rows_to_keep[ls_idx] = False
        if find_largest_smaller_column(board[rows_to_keep], hand[i]) < 4:
            conditions[i] = 1
    return conditions


@njit
def heuristic_low_eat_cost(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if np.all(hand[i] < board[:,2]) and np.min(board[:,0])==1:
            conditions[i]=1
    return conditions