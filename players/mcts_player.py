from players.player import Player
from config import N_OPP, N_INITIAL_CARDS
import numpy as np
from tree import montecarlo_tree_search

class MCTSPlayer(Player):
 
    def __init__(self, rng, budget=3000):
        self.unrevealed_cards = np.arange(1,104+1, dtype=np.int8)
        self.round_played = 0
        self.rng = rng
        self.M = budget

    def initialize_random_hands(self):
        return self.rng.choice(self.unrevealed_cards, 
                                size=(N_OPP,N_INITIAL_CARDS-self.round_played), 
                                replace=False)

    def shrink_unrevealed_cards(self, cards):
        self.unrevealed_cards = self.unrevealed_cards[~np.isin(self.unrevealed_cards,cards)]
        
    def run(self, board: list[list[int]], hand: list[int], 
            prev_moves: list[int], scores: list[int]) -> int:

        #First round
        if np.all(board[:, 1] == 1) and np.all(np.array(scores) == 0):
            self.shrink_unrevealed_cards(hand)
            self.shrink_unrevealed_cards(board[:, 2])

        self.shrink_unrevealed_cards(prev_moves)
        card = montecarlo_tree_search(board=board,
                                      unrevealed_cards=self.unrevealed_cards,
                                      hand=hand,
                                      budget=self.M,
                                      exploration=30,
                                      rng=self.rng)

        self.round_played += 1

        return card