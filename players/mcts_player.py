from players.player import Player
from config import N_OPP, N_INITIAL_CARDS
import numpy as np
from collections import deque
from copy import copy
from tree import Node

class MCTSPlayer(Player):
 
    def __init__(self, rng, budget=3000):
        self.unrevealed_cards = np.arange(1,104+1, dtype=np.int8)
        self.round_played = 0
        self.rng = rng
        self.M = budget

    def initialize_random_hands(self):
        return self.rng.choice(self.unrevealed_cards, 
                                size=(N_OPP,N_INITIAL_CARDS-self.round_played), 
                                replace=False).tolist()

    def shrink_unrevealed_cards(self, cards):
        self.unrevealed_cards = self.unrevealed_cards[~np.isin(self.unrevealed_cards,cards)]
    
    def openLoop(self, board, hand):

        root = Node(cards_to_play=np.full(len(hand), -1),
                    hand = set(hand),
                    rng=self.rng
                    )

        for i in range(self.M):
            opp_hands = self.initialize_random_hands()
            hands = np.vstack((hand.copy(), opp_hands))
            hands.flags.writeable = False
            root.select(board=board.copy(), hands=hands)

        max_visits = 0
        max_visits_card = -1

        for card, child in root.children.items():
            
            if child.n_visits > max_visits:
                max_visits = child.n_visits
                max_visits_card = card

        return max_visits_card
        
    def run(self, board: list[list[int]], hand: list[int], 
            prev_moves: list[int], scores: list[int]) -> int:

        #First round
        if np.all(board[:, 1] == 1) and np.all(np.array(scores) == 0):
            self.shrink_unrevealed_cards(hand)
            self.shrink_unrevealed_cards(board[:, 2])

        self.shrink_unrevealed_cards(prev_moves)
        card = self.openLoop(board, hand)
        self.round_played += 1

        return card