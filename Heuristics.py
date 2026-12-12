from numba import njit
from Helper import findLargestSmaller, findLargestSmallerColumn, findSmallestBullSum, maxPairwiseDistances#, minPairwiseDistances
import numpy as np

#Some pretty bad heuristics

@njit
def heuristicLowest(hand):        
    return (hand == np.min(hand)).astype(np.int64)

@njit
def heuristicCloseness(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if ((board[:,2] < hand[i]) & (board[:,2] + 5 > hand[i])).sum():
            conditions[i] = 1
    return conditions

@njit
def heuristicSafe(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if findLargestSmallerColumn(board, hand[i]) <= 2:
            conditions[i] = 1
    return conditions

@njit
def heuristicIsolated(hand):
    conditions = np.zeros_like(hand)
    maxDistanceCards = maxPairwiseDistances(hand)
    for i in range(len(hand)):
        if hand[i] in maxDistanceCards:
            conditions[i] = 1
    return conditions


# Is supposed to encourage placing cards, That are still safe when the target row is taken by opponent
@njit
def heuristicRobustAgainstTake(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        lsIdx = findLargestSmaller(board, hand[i])
        if lsIdx == -1:
            continue

        rowsToKeep = np.ones(len(board), dtype=np.bool)
        rowsToKeep[lsIdx] = False
        if findLargestSmallerColumn(board[rowsToKeep], hand[i]) < 4:
            conditions[i] = 1
    return conditions


@njit
def heuristicLowEatCost(board, hand):
    conditions = np.zeros_like(hand)
    for i in range(len(hand)):
        if np.all(hand[i] < board[:,2]) and np.min(board[:,0])==1:
            conditions[i]=1
    return conditions