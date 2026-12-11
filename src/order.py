"""Reproduce mixed-method trials or group methods to isolate their working sets."""
import random

def schedule(cases, methods, repeats, seed, style, process=0):
    if style=='mixed':
        for rep in range(repeats+1):
            rng=random.Random(seed+rep)
            names=list(cases);rng.shuffle(names)
            for name in names:
                arms=list(methods);rng.shuffle(arms)
                for arm in arms:yield rep,name,arm
        return
    arms=list(methods)
    random.Random(seed+process*41).shuffle(arms)
    for i,arm in enumerate(arms):
        for rep in range(repeats+1):
            names=list(cases)
            random.Random(seed+31*i+19*process+rep).shuffle(names)
            for name in names:yield rep,name,arm
