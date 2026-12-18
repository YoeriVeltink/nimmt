import numpy as np
from copy import deepcopy, copy
from collections import deque
from players.partially_fixed_player import PartiallyFixedPlayer
from players.random_player import RandomPlayer
from players.heuristics_player import HeuristicsPlayer
from game_state import GameState

class Node:
    def __init__(self, cards_to_play: deque, hand: set, board: np.ndarray):
        self.cards_to_play = cards_to_play
        self.n_visits = 0
        self.total_score = 0
        self.children = dict()
        self.board = board
        self.hand = hand

    def ucb(self, n_parent_visits):
        if self.n_visits == 0:
            return np.inf

        exploration_param = 30
        return self.total_score/self.n_visits + np.sqrt(exploration_param*np.log(n_parent_visits)/self.n_visits)

    def update_score(self, score):
        self.total_score += score
        self.n_visits += 1

    def select(self, hands: np.ndarray, rng):
        if not self.hand:
            rollout_score = self.rollout(hands, rng)        
        elif not self.children:
            rollout_score = self.expand(hands, rng)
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
                rollout_score = child.rollout(hands, rng)
                child.update_score(rollout_score)
            else:
                #No unvisited children
                rollout_score = self.children[max_card].select(hands, rng)

        self.update_score(rollout_score)
        return rollout_score
        
    def expand(self, hands, rng):
        for card in self.hand:

            new_cards_to_play = copy(self.cards_to_play)
            new_cards_to_play.appendleft(card)

            new_hand = copy(self.hand)
            new_hand.remove(card)

            self.children[card] = Node(
                                    cards_to_play=new_cards_to_play, 
                                    hand=new_hand,
                                    board=self.board
                                    )

        #When child nodes are first initialized just play the first one
        card = next(iter(self.children))
        rollout_score = self.children[card].rollout(hands, rng)
        self.children[card].update_score(rollout_score)

        return rollout_score

    def rollout(self, hands, rng):
        gs = GameState(hands=hands, 
                       initial_board_cards=self.board[:,2].copy(), 
                       depths=self.board[:,1].copy(), 
                       scores=[0,0,0,0], 
                       players = [PartiallyFixedPlayer(rng, copy(self.cards_to_play)), 
                                  RandomPlayer(rng=rng), 
                                  RandomPlayer(rng=rng), 
                                  RandomPlayer(rng=rng)]
                                  )

        return -gs.scores[0]
