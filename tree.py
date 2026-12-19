import numpy as np
from copy import deepcopy, copy
from collections import deque
from players.partially_fixed_player import PartiallyFixedPlayer
from players.random_player import RandomPlayer
from players.heuristics_player import HeuristicsPlayer
from game_state import _lay, _reveal
from config import N_PLAYERS
from numba import njit

class Node:
    def __init__(self, cards_to_play: np.ndarray, hand: set, rng: np.random.Generator):
        self.cards_to_play = cards_to_play
        self.n_visits = 0
        self.total_score = 0
        self.children = dict()
        self.hand = hand
        self.rng = rng

    def ucb(self, n_parent_visits):
        if self.n_visits == 0:
            return np.inf

        exploration_param = 30
        return self.total_score/self.n_visits + np.sqrt(exploration_param*np.log(n_parent_visits)/self.n_visits)

    def update_score(self, score):
        self.total_score += score
        self.n_visits += 1

    def select(self, board: np.ndarray, hands: np.ndarray):
        if not self.hand:
            rollout_score = self.rollout(board, hands)        
        elif not self.children:
            rollout_score = self.expand(board, hands)
        else:
            max_ucb = -np.inf
            max_card = next(iter(self.children)) #first key

            #First element twice, not efficient but robust for now with the neginf
            for card, child in self.children.items():
                child_ucb = child.ucb(self.n_visits)
                if child_ucb > max_ucb:
                    max_ucb = child_ucb
                    max_card = card

            #An unvisited child node
            if max_ucb == np.inf:
                child = self.children[max_card]
                rollout_score = child.rollout(board, hands)
                child.update_score(rollout_score)
            else:
                #No unvisited children
                rollout_score = self.children[max_card].select(board, hands)

        self.update_score(rollout_score)
        return rollout_score
        
    def expand(self, board, hands):
        for card in self.hand:

            new_cards_to_play = copy(self.cards_to_play)
            for i in range(len(new_cards_to_play)):
                if new_cards_to_play[i] == -1:
                    new_cards_to_play[i] = card
                    break

            new_hand = copy(self.hand)
            new_hand.remove(card)

            self.children[card] = Node(
                                    cards_to_play=new_cards_to_play, 
                                    hand=new_hand,
                                    rng=self.rng
                                    )

        #When child nodes are first initialized just play the first one
        card = next(iter(self.children))
        rollout_score = self.children[card].rollout(board, hands)
        self.children[card].update_score(rollout_score)

        return rollout_score

    #Assumes hand order for random opponents is random
    def rollout(self, board, hands):

        card_queue = copy(self.cards_to_play)

        #Pop the hand in a random order and fill the queue
        randomized_hand_remainder = self.rng.choice(list(self.hand), size=len(self.hand), replace=False)

        for i in range(len(card_queue)):
            if card_queue[i] == -1:
                card_queue[i:] = randomized_hand_remainder
                break

        return _rollout_kernel(board, hands, card_queue)

@njit
def _rollout_kernel(board, hands, card_queue):
    scores = np.zeros(N_PLAYERS)
    hand_len = len(hands[0])

    for i in range(hand_len):
    
        cards_played = np.full(N_PLAYERS, -1)

        for j in range(N_PLAYERS):

            #Assume mcts is 0-th hand
            if j == 0:
                card = card_queue[i]
            else:
                card = hands[j][i]

            cards_played[j] = card

        _reveal(board, scores, cards_played)

    return -scores[0]