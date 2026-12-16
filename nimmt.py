from game_state import GameState
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.highest_player import HighestPlayer
from players.montecarlo_player import MontecarloPlayer
from players.mcts_player import MCTSPlayer
import numpy as np

def main():

    #draw hands
    rng = np.random.default_rng(seed=42)

    scores_across = []

    S = 1000
    for i in range(S):
        cards = np.arange(104)+1
        rng.shuffle(cards)
        cards = list(cards)

        gs = GameState(hands=[cards[:10],
                                cards[10:20],
                                cards[20:30],
                                cards[30:40]],
                        initialBoardCards=cards[40:44],
                        depths=[1,1,1,1],
                        scores=[0,0,0,0],
                        # players=[RandomPlayer(), RandomPlayer(), HeuristicsAPlayer(), HeuristicsAPlayer()]
                        players=[MCTSPlayer(budget=10000), HeuristicsPlayer(), HeuristicsPlayer(), HeuristicsPlayer()]
                        )  
        
        scores_across.append(np.array(gs.scores))  
        print(f"{i+1}/{S}", gs.scores)

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))

if __name__ == "__main__":
    main()
