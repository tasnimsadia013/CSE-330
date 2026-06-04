# featureExtractors.py
# --------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"Feature extractors for Pacman game states"

from game import Directions, Actions
import util
import os

class FeatureExtractor:
    def getFeatures(self, state, action):
        """
          Returns a dict from features to counts
          Usually, the count will just be 1.0 for
          indicator functions.
        """
        util.raiseNotDefined()

class IdentityExtractor(FeatureExtractor):
    def getFeatures(self, state, action):
        feats = util.Counter()
        feats[(state,action)] = 1.0
        return feats

class CoordinateExtractor(FeatureExtractor):
    def getFeatures(self, state, action):
        feats = util.Counter()
        feats[state] = 1.0
        feats['x=%d' % state[0]] = 1.0
        feats['y=%d' % state[0]] = 1.0
        feats['action=%s' % action] = 1.0
        return feats

def closestFood(pos, food, walls):
    """
    closestFood -- this is similar to the function that we have
    worked on in the search project; here its all in one place
    """
    fringe = [(pos[0], pos[1], 0)]
    expanded = set()
    while fringe:
        pos_x, pos_y, dist = fringe.pop(0)
        if (pos_x, pos_y) in expanded:
            continue
        expanded.add((pos_x, pos_y))
        # if we find a food at this location then exit
        if food[pos_x][pos_y]:
            return dist
        # otherwise spread out from the location to its neighbours
        nbrs = Actions.getLegalNeighbors((pos_x, pos_y), walls)
        for nbr_x, nbr_y in nbrs:
            fringe.append((nbr_x, nbr_y, dist+1))
    # no food found
    return None

def closestEntityManhattan(pos, entities):
    """
    Returns Manhattan distance from pos to the closest entity location.
    """
    if not entities:
        return None
    return min(util.manhattanDistance(pos, (int(ex), int(ey))) for ex, ey in entities)

def closestEntity(pos, entities):
    """
    Returns closest entity tuple and Manhattan distance.
    """
    if not entities:
        return None, None
    best = None
    best_dist = None
    for ex, ey in entities:
        dist = util.manhattanDistance(pos, (int(ex), int(ey)))
        if best_dist is None or dist < best_dist:
            best = (int(ex), int(ey))
            best_dist = dist
    return best, best_dist

class SimpleExtractor(FeatureExtractor):
    """
    Returns simple features for a basic reflex Pacman:
    - whether food will be eaten
    - how far away the next food is
    - whether a ghost collision is imminent
    - whether a ghost is one step away
    """

    def getFeatures(self, state, action):
        # extract the grid of food/walls and detailed ghost state
        food = state.getFood()
        walls = state.getWalls()
        ghostStates = state.getGhostStates()
        capsules = state.getCapsules()

        features = util.Counter()

        features["bias"] = 1.0

        # compute the location of pacman after he takes the action
        x, y = state.getPacmanPosition()
        dx, dy = Actions.directionToVector(action)
        next_x, next_y = int(x + dx), int(y + dy)

        dangerousGhosts = []
        scaredGhosts = []
        for ghost in ghostStates:
            gpos = ghost.getPosition()
            if gpos is None:
                continue
            if ghost.scaredTimer > 0:
                scaredGhosts.append(gpos)
            else:
                dangerousGhosts.append(gpos)

        # keep original feature name for compatibility, but now this means dangerous ghosts only
        features["#-of-ghosts-1-step-away"] = sum(
            (next_x, next_y) in Actions.getLegalNeighbors(g, walls)
            for g in dangerousGhosts
        )

        features["#-of-scared-ghosts-1-step-away"] = sum(
            (next_x, next_y) in Actions.getLegalNeighbors(g, walls)
            for g in scaredGhosts
        )

        # if there is no danger of ghosts then add the food feature
        if not features["#-of-ghosts-1-step-away"] and food[next_x][next_y]:
            features["eats-food"] = 1.0

        # encourage eating scared ghosts when adjacent
        if (next_x, next_y) in set((int(gx), int(gy)) for gx, gy in scaredGhosts):
            features["eats-scared-ghost"] = 1.0

        dist = closestFood((next_x, next_y), food, walls)
        if dist is not None:
            # make the distance a number less than one otherwise the update
            # will diverge wildly
            features["closest-food"] = float(dist) / (walls.width * walls.height)

        dangerDist = closestEntityManhattan((next_x, next_y), dangerousGhosts)
        if dangerDist is not None:
            # higher value when dangerous ghost is very near
            features["dangerous-ghost-nearness"] = 1.0 / (dangerDist + 1.0)

        scaredDist = closestEntityManhattan((next_x, next_y), scaredGhosts)
        if scaredDist is not None:
            # lower is better; negative weight should make Pacman chase scared ghosts
            features["closest-scared-ghost"] = float(scaredDist) / (walls.width * walls.height)

        # NEW: timer-feasibility feature for scared ghost pursuit
        # Positive if nearest scared ghost is reachable before scaredTimer expires.
        nearest_scared_state = None
        nearest_scared_dist = None
        for ghost in ghostStates:
            if ghost.scaredTimer <= 0 or ghost.getPosition() is None:
                continue
            gpos = ghost.getPosition()
            dist = util.manhattanDistance((next_x, next_y), (int(gpos[0]), int(gpos[1])))
            if nearest_scared_dist is None or dist < nearest_scared_dist:
                nearest_scared_dist = dist
                nearest_scared_state = ghost
        if nearest_scared_state is not None and nearest_scared_dist is not None:
            timer_left = float(nearest_scared_state.scaredTimer)
            # Margin > 0 means likely catchable; normalized to stable scale.
            features["scared-ghost-catchable-margin"] = (timer_left - float(nearest_scared_dist)) / 40.0

        # NEW: capsule-conditional danger feature
        # When dangerous ghosts are nearby, encourage moving toward capsule.
        if dangerDist is not None and dangerDist <= 4:
            _, capsule_dist = closestEntity((next_x, next_y), capsules)
            if capsule_dist is not None:
                features["capsule-distance-under-danger"] = float(capsule_dist) / (walls.width * walls.height)
                features["has-capsule-path-under-danger"] = 1.0
        disabled = os.environ.get("PACMAN_DISABLE_FEATURES", "").strip()
        if disabled:
            disabled_set = set(x.strip() for x in disabled.split(",") if x.strip())
            for k in list(features.keys()):
                if k in disabled_set:
                    del features[k]

        features.divideAll(10.0)
        return features
