import matplotlib.pyplot as plt
from Player import Player
from copy import copy, deepcopy
import numpy as np
from Helper import findLargestSmaller, findSmallestBullSum, buildLookupTable

N_PLAYERS = 4
N_OPP = N_PLAYERS - 1
N_INITIAL_CARDS = 10
N_CARDS = 104
ROWS = 4
BULLS = buildLookupTable()

class GameState:
    def __str__(self):
        return f"Board: {self.board} \n hands: {self.hands} \n Scores: {self.scores}"
 
    def __init__(self, 
                 hands: list[list[int]],
                 initialBoardCards: list[int], 
                 depths: list[int],
                 scores: list[int],
                 players: list[Player]):


        if not (len(initialBoardCards) == ROWS):
            raise ValueError("Invalid number of initial board cards")
        
        if not (len(hands) ==  len(scores) == N_PLAYERS):
            raise ValueError("Invalid number of hands or scores")

        handLen = len(hands[0])
        if not all(len(hand) == handLen for hand in hands):
            raise ValueError("Some hands are not equal in length")

        self.scores = scores
        self.hands = hands
        self.players = players

        self.board = np.zeros(shape=(ROWS,3), dtype=np.int64)
        self.board[:, 2] = initialBoardCards
        self.board[:, 1] = depths
        self.board[:, 0] = BULLS[initialBoardCards]

        prevMoves = []

        for i in range(handLen):

            cardsPlayed = []
            
            for j in range(len(players)):

                #Cyclic permute via slicing such that each Player sees its score as first in list
                card = players[j].run(
                    deepcopy(self.board), copy(hands[j]), copy(prevMoves), scores[j:] + scores[:j]
                    )

                if card in hands[j]:
                    hands[j].remove(card)
                    cardsPlayed.append(card)
                else:
                    raise ValueError(f"Invalid card played by player {j}")

            self.reveal(cardsPlayed)
            prevMoves = cardsPlayed


    def lay(self, card):
        readOnlyBoard = deepcopy(self.board)

        row_idx = findLargestSmaller(readOnlyBoard, card)

        penalty = 0

        #TODO Ask bot to replace a row by their own internal rules
        if row_idx == -1:
            #for now just take the row with least bulls
            row_idx = findSmallestBullSum(readOnlyBoard)
            row = self.board[row_idx]
            penalty = row[0]
            row[0] = BULLS[card]
            row[1] = 1
            row[2] = card
        else:
            row = self.board[row_idx]
            if row[1] == 5:
                penalty = row[0]
                row[0] = BULLS[card]
                row[1] = 1
            else:
                row[0] += BULLS[card]
                row[1] += 1
            row[2] = card

        return penalty
    
    def reveal(self, cards):
        sorted_cards = sorted(cards)
        for i in range(len(sorted_cards)):           
            penalty = self.lay(sorted_cards[i])

            for j in range(N_PLAYERS):
                if sorted_cards[i] == cards[j]:
                    self.scores[j] += penalty