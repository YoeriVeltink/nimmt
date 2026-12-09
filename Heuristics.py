from numba import njit
from Helper import findLargestSmaller, findLargestSmallerColumn, findSmallestBullSum
import numpy as np

#Some pretty bad heuristics

@njit
def heuristicLowest(hand):        
    return (hand == np.min(hand))

@njit
def heuristicCloseness(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if ((board[:,2] < hand[i]) & (board[:,2] + 5 > hand[i])).sum():
            conditions[i] = True
    return conditions

@njit
def heuristicSafe(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if findLargestSmallerColumn(board, hand[i]) <= 2:
            conditions[i] = True
    return conditions

@njit
def heuristicLowEatCost(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if np.all(hand[i] < board[:,2]) and np.min(board[:,0])==1:
            conditions[i]=True
    return conditions