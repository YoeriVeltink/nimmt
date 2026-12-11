from GameState import GameState
from HeuristicsPlayer import HeuristicsPlayer
import numpy as np

def main():

    #draw hands
    rng = np.random.default_rng(seed=42)

    scores_across = []

    for i in range(100):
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
                        players=[HeuristicsPlayer(), HeuristicsPlayer(), HeuristicsPlayer(), HeuristicsPlayer()]
                        )  
        scores_across.append(np.array(gs.scores))  

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))

if __name__ == "__main__":
    main()
