from GameState import GameState
from HeuristicsPlayer import HeuristicsPlayer
from RandomPlayer import RandomPlayer
from HighestPlayer import HighestPlayer
from MontecarloPlayer import MontecarloPlayer
from MCTSPlayer import MCTSPlayer
import numpy as np
import matplotlib.pyplot as plt

def main():

    #draw hands
    rng = np.random.default_rng(seed=42)
    cards = np.arange(104)+1
    rng.shuffle(cards)
    cards = list(cards)

    S = 1000
    BUDGET = 10000

    gs = GameState(hands=[cards[:10],
                                    cards[10:20],
                                    cards[20:30],
                                    cards[30:40]],
                            initialBoardCards=cards[40:44],
                            depths=[1,1,1,1],
                            scores=[0,0,0,0],
                            # players=[RandomPlayer(), RandomPlayer(), HeuristicsAPlayer(), HeuristicsAPlayer()]
                            players=[MCTSPlayer(budget=BUDGET, exploration=46.8), HeuristicsPlayer(), HeuristicsPlayer(), HeuristicsPlayer()]
                            )  

    step_size = 0.9
    last_score = gs.scores[0]
    last_exploration = 46.8
    sign = 1

    scores_across = []
    explorations = []


    for i in range(S):
        cards = np.arange(104)+1
        rng.shuffle(cards)
        cards = list(cards)

        exploration = sign * step_size + last_exploration 
        exploration = max(exploration, 1)

        gs = GameState(hands=[cards[:10],
                                cards[10:20],
                                cards[20:30],
                                cards[30:40]],
                        initialBoardCards=cards[40:44],
                        depths=[1,1,1,1],
                        scores=[0,0,0,0],
                        # players=[RandomPlayer(), RandomPlayer(), HeuristicsAPlayer(), HeuristicsAPlayer()]
                        players=[MCTSPlayer(budget=BUDGET, exploration=exploration), HeuristicsPlayer(), HeuristicsPlayer(), HeuristicsPlayer()]
                        )  
        
        scores_across.append(np.array(gs.scores))  
        explorations.append(exploration)

        print(f"{i+1}/{S}, exploration: {exploration}", gs.scores)

        #worse
        if gs.scores[0] > last_score:
            sign *= -1

        last_score = gs.scores[0]
        last_exploration = exploration

        print("Scores so far:", np.mean(scores_across, axis=0), np.std(scores_across, axis=0))



    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))

    fig, ax = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(10,10))

    my_scores = np.array(scores_across)[:, 0]

    ax[0].plot(my_scores)
    ax[0].set_title(f"Score and Exploration parameter (Montecarlo budget = {BUDGET})")
    ax[0].set_ylabel("Score", fontsize=10)

    ax[1].plot(np.convolve(my_scores, np.ones(10)/10, mode='valid'))
    ax[1].set_ylabel("Rolling mean (10) Score", fontsize=10)

    ax[2].plot(explorations)
    ax[2].set_ylabel("Exploration parameter", fontsize=10)
    ax[2].set_xlabel("Game iteration")

    fig.savefig("tuning.png")

if __name__ == "__main__":
    main()
