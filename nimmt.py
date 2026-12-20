from game_state import GameState
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.highest_player import HighestPlayer
from players.montecarlo_player import MontecarloPlayer
from players.mcts_player import MCTSPlayer
import numpy as np
from config import N_OPP, N_PLAYERS

def main():

    rng = np.random.default_rng(seed=42)
    scores_across = []

    cards = np.arange(104)+1

    S = 1000
    for i in range(S):
        rng.shuffle(cards)
        gs = GameState(hands=[cards[:10],
                                cards[10:20],
                                cards[20:30],
                                cards[30:40]],
                        initial_board_cards=cards[40:44],
                        depths=[1,1,1,1],
                        scores=[0,0,0,0],
                        players=[MCTSPlayer(budget=1000, rng=rng),
                                 HeuristicsPlayer(rng=rng),
                                 HeuristicsPlayer(rng=rng),
                                 HeuristicsPlayer(rng=rng)
                                 ]
                        )
        
        scores_across.append(np.array(gs.scores))  
        print(f"{i+1}/{S}", gs.scores)

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))
    print("Winrate:",np.sum((np.argmin(scores_across, axis=1)==0))/len(scores_across))
if __name__ == "__main__":
    main()
