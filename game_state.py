from players.player import Player
from players.random_player import RandomPlayer
from copy import copy, deepcopy
import numpy as np
from helper import find_largest_smaller, find_smallest_bull_sum
from config import ROWS, N_PLAYERS, BULLS, N_CARDS
from numba import njit, literal_unroll

@njit
def _lay(board, card):
    read_only_board = board.copy()

    row_idx = find_largest_smaller(read_only_board, card)

    penalty = 0

    #TODO Ask bot to replace a row by their own internal rules
    if row_idx == -1:
        #for now just take the row with least bulls
        row_idx = find_smallest_bull_sum(read_only_board)
        row = board[row_idx]
        penalty = row[0]
        row[0] = BULLS[card]
        row[1] = 1
        row[2] = card
    else:
        row = board[row_idx]
        if row[1] == 5:
            penalty = row[0]
            row[0] = BULLS[card]
            row[1] = 1
        else:
            row[0] += BULLS[card]
            row[1] += 1
        row[2] = card

    return penalty

@njit
def _reveal(board, scores, cards: np.ndarray):
    sorted_cards = np.sort(cards) #sorted copy
    for i in range(len(sorted_cards)):           
        penalty = _lay(board, sorted_cards[i])

        for j in range(N_PLAYERS):
            if sorted_cards[i] == cards[j]:
                scores[j] += penalty

#Convert from boolean array representation to card numbers
@njit
def _get_hand(hands, hand_idx):
    return np.where(hands[hand_idx])[0]

class GameState:
    def __str__(self):
        return f"Board: {self.board} \n hands: {self.hands} \n Scores: {self.scores}"

    def __init__(self, 
                 hands: np.ndarray,
                 initial_board_cards: list[int], 
                 depths: list[int],
                 scores: np.ndarray,
                 players: list[Player]):

        if not (len(initial_board_cards) == ROWS):
            raise ValueError("Invalid number of initial board cards")
        
        if not (len(hands) ==  len(scores) == N_PLAYERS):
            raise ValueError("Invalid number of hands or scores")

        hand_len = len(hands[0])
        if not all(len(hand) == hand_len for hand in hands):
            raise ValueError("Some hands are not equal in length")

        self.scores = scores

        #convert hands to bool array 
        self.hands = np.zeros(shape=(N_PLAYERS, N_CARDS + 1), dtype=np.bool_)

        for i in range(N_PLAYERS):
            self.hands[i][hands[i]] = True

        self.players = players
        self.board = np.zeros(shape=(ROWS,3), dtype=np.int64)
        self.board[:, 2] = initial_board_cards
        self.board[:, 1] = depths
        self.board[:, 0] = BULLS[initial_board_cards]

        prev_moves = []

        for i in range(hand_len):

            cards_played = np.full(N_PLAYERS, -1)
            
            for j in range(len(players)):

                #Cyclic permute via slicing such that each Player sees its own score as first in list
                card = players[j].run(
                    self.board.copy(), _get_hand(self.hands, j), copy(prev_moves), np.concatenate((scores[j:], scores[:j]))
                    )

                if self.hands[j][card]:
                    self.hands[j][card] = False
                    cards_played[j] = card
                else:
                    raise ValueError(f"Invalid card played by player {j}")

            _reveal(self.board, self.scores, cards_played)
            prev_moves = cards_played