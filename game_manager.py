from players.player import Player
import numpy as np
from game_state import GameState
from helper import find_largest_smaller, find_smallest_bull_sum
from config import ROWS, N_PLAYERS, BULLS, N_CARDS
from numba import njit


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

def play_game(initial_hands: np.ndarray,
              initial_board_cards: np.array, 
              depths: np.array,
              scores: np.array,
              players: list[Player]):

        if not (len(initial_board_cards) == ROWS):
            raise ValueError("Invalid number of initial board cards")
        
        if not (len(initial_hands) ==  len(scores) == N_PLAYERS):
            raise ValueError("Invalid number of hands or scores")

        hand_len = len(initial_hands[0])
        if not all(len(hand) == hand_len for hand in initial_hands):
            raise ValueError("Some hands are not equal in length")

        #convert hands to bool array 
        hands = np.zeros(shape=(N_PLAYERS, N_CARDS + 1), dtype=np.bool_)

        for i in range(N_PLAYERS):
            hands[i][initial_hands[i]] = True

        board = np.zeros(shape=(ROWS,3), dtype=np.int64)
        board[:, 2] = initial_board_cards
        board[:, 1] = depths
        board[:, 0] = BULLS[initial_board_cards]

        prev_moves = np.zeros(N_PLAYERS, dtype=np.int8)

        game_history = list()

        for i in range(hand_len):

            cards_played = np.zeros(N_PLAYERS, dtype=np.int8)
            
            for j in range(len(players)):

                #Cyclic permute via slicing such that each Player sees its own score as first in list
                cards_played[j] = players[j].run(
                    board.copy(), _get_hand(hands, j), prev_moves.copy(), np.concatenate((scores[j:], scores[:j]))
                    )

            game_history.append(GameState(N_PLAYERS, board.copy(), scores.copy(), hands.copy(), cards_played.copy()))

            for j in range(len(players)):
                if hands[j][cards_played[j]]:
                    hands[j][cards_played[j]] = False
                else:
                    raise ValueError(f"Invalid card played by player {j}")


            _reveal(board, scores, cards_played)
            prev_moves = cards_played

        #Final game state with no moves playes
        game_history.append(GameState(N_PLAYERS, board.copy(), scores.copy(), hands.copy(), np.zeros(N_PLAYERS)))

        return game_history
