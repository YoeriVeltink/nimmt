from numba import njit

#returns index of the largest face that is smaller than 'card' 

@njit
def findLargestSmaller(board, card):
    largest_smaller_index = -1
    largest_smaller_value = -1
    for i in range(4): #four rows in board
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