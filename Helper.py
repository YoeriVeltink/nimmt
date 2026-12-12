from numba import njit
import numpy as np

#returns index of the largest face that is smaller than 'card' 
@njit
def findLargestSmaller(board, card):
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
def findLargestSmallerColumn(board, card):
    largest_smaller_index = findLargestSmaller(board, card)

    if largest_smaller_index == -1:
        return 6
    
    return board[largest_smaller_index,1]

@njit
def findSmallestBullSum(board):
    smallest_index = -1
    smallest_value = 100
    for i in range(4):
        bull_sum = board[i,0]
        if bull_sum < smallest_value:
            smallest_value = bull_sum
            smallest_index = i
    return smallest_index

@njit
def maxPairwiseDistances(hand: np.ndarray):
    distMatrix = np.abs(hand[:, None] - hand[None, :])
    distSums = distMatrix.sum(axis=1)
    maximum = np.max(distSums)
    return hand[distSums == maximum]



def buildLookupTable():
    lookupTable = np.zeros(105, dtype=np.int64)   # indices 0..104, ignore index 0
    for c in range(1, 105):
        if c == 55:
            lookupTable[c] = 7
        elif c % 11 == 0:
            lookupTable[c] = 5
        elif c % 10 == 0:
            lookupTable[c] = 3
        elif c % 5 == 0:
            lookupTable[c] = 2
        else:
            lookupTable[c] = 1
    return lookupTable

def ReadOnly(arr: np.ndarray):
    
    ro = arr.view()
    ro.flags.writeable = False

    return ro