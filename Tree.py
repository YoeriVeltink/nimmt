import numpy as np
from copy import deepcopy, copy
from collections import deque
from PartiallyFixedPlayer import PartiallyFixedPlayer
from RandomPlayer import RandomPlayer
from HeuristicsPlayer import HeuristicsPlayer
from GameState import GameState

class Node:
    def __init__(self, cards_to_play: deque, hand: set, board: np.ndarray, exploration: float):
        self.cards_to_play = cards_to_play
        self.n_visits = 0
        self.total_score = 0
        self.children = dict()
        self.board = board
        self.hand = hand
        self.exploration = exploration

    def ucb(self, n_parent_visits):
        if self.n_visits == 0:
            return np.inf

        return self.total_score/self.n_visits + np.sqrt(self.exploration*np.log(n_parent_visits)/self.n_visits)

    def update_score(self, score):
        self.total_score += score
        self.n_visits += 1

    def select(self, hands: np.ndarray):

        if not self.hand:
            rollout_score = self.rollout(hands)        
        elif not self.children:
            rollout_score = self.expand(hands)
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
                rollout_score = child.rollout(hands)
                child.update_score(rollout_score)
            else:
                #No unvisited children
                rollout_score = self.children[max_card].select(hands)

        self.update_score(rollout_score)
        return rollout_score
        
    def expand(self, hands):
        for card in self.hand:

            new_cards_to_play = copy(self.cards_to_play)
            new_cards_to_play.appendleft(card)

            new_hand = copy(self.hand)
            new_hand.remove(card)

            self.children[card] = Node(
                                    cards_to_play=new_cards_to_play, 
                                    hand=new_hand,
                                    board=self.board,
                                    exploration=self.exploration
                                    )

        #When child nodes are first initialized just play the first one
        card = next(iter(self.children))
        rollout_score = self.children[card].rollout(hands)
        self.children[card].update_score(rollout_score)

        return rollout_score

    def rollout(self, hands):
        gs = GameState(hands=deepcopy(hands), 
                       initialBoardCards=copy(self.board[:,2]), 
                       depths=copy(self.board[:,1]), 
                       scores=[0,0,0,0], 
                       players = [PartiallyFixedPlayer(copy(self.cards_to_play)), 
                                  RandomPlayer(), RandomPlayer(), RandomPlayer()])

        return -gs.scores[0]
