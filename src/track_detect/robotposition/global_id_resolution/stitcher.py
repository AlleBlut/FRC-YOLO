import numpy as np


class TrackletStitcher:
    def __init__(self, n_robots=6):
        if n_robots < 1:
            raise ValueError("n_robots must be at least 1")
        self.n_robots = n_robots  # number of actual robots in the scene

    def build_galleries(self, tracker_ids, embeddings):
        """Creates galleries, which associates tracked_ids to mean embedding vectors

        Args:
            tracker_ids (_type_): _description_
            embeddings (_type_): _description_

        Returns:
            _dict_: returns a galleries  dict that holds representative emb values of tracklets where
        keys are the unique tracker ids \n
        values are the mean embedding vectors
        """
        tracker_ids = np.asarray(tracker_ids)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if tracker_ids.ndim != 1 or embeddings.ndim != 2:
            raise ValueError("tracker_ids must be 1D and embeddings must be 2D")
        if len(tracker_ids) != len(embeddings):
            raise ValueError("tracker_ids and embeddings must have the same length")

        # galleries is a dict that holds representative emb values of tracklets where
        #! keys are the unique tracker ids
        #! values are the mean embedding vectors
        galleries = {}
        for tid in np.unique(tracker_ids):
            if tid < 0:  # -1 ids dont have embeddings assigned
                continue
            # create boolean mask, filters for current tid in the .npz file order
            mask = tracker_ids == tid
            # get embeddings of current tid
            tid_embs = embeddings[mask]
            valid = np.isfinite(tid_embs).all(axis=1)  # check emb validity
            if valid.any():  # check if there are any embeddings at all
                galleries[int(tid)] = tid_embs[valid].mean(axis=0)  # create galleries
        return galleries

    def stitch(
        self, galleries, cooccurring_pairs=(), tracklet_support=None, max_dist=0.6
    ):
        """Merge similar non-overlapping tracklets, leaving excess tracks unmapped."""
        tids = sorted(galleries)
        if not tids:
            return {}
        if not 0 <= max_dist <= 2:
            raise ValueError("max_dist must be between 0 and 2")

        matrix = np.asarray([galleries[tid] for tid in tids], dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Each gallery must be a 1D embedding vector")
        if not np.isfinite(matrix).all():
            raise ValueError("Gallery embeddings must contain only finite values")

        norms = np.linalg.norm(matrix, axis=1)
        normalized = np.zeros_like(matrix)
        nonzero = norms > 0
        normalized[nonzero] = matrix[nonzero] / norms[nonzero, None]
        distances = np.clip(1.0 - normalized @ normalized.T, 0.0, 2.0)
        distances[~nonzero, :] = 1.0
        distances[:, ~nonzero] = 1.0

        cannot_link = {
            (min(int(first), int(second)), max(int(first), int(second)))
            for first, second in cooccurring_pairs
            if first != second
        }
        print(f"cannot link {cannot_link}")
        support = tracklet_support or {}
        clusters = [{tid} for tid in tids]
        positions = {tid: index for index, tid in enumerate(tids)}

        while True:
            best_merge = None
            for first_index in range(len(clusters)):
                for second_index in range(first_index + 1, len(clusters)):
                    first_cluster = clusters[first_index]
                    second_cluster = clusters[second_index]
                    if any(
                        (min(first, second), max(first, second)) in cannot_link
                        for first in first_cluster
                        for second in second_cluster
                    ):
                        continue

                    distance = float(
                        np.mean(
                            [
                                distances[positions[first], positions[second]]
                                for first in first_cluster
                                for second in second_cluster
                            ]
                        )
                    )
                    candidate = (
                        distance,
                        min(first_cluster),
                        first_index,
                        second_index,
                    )
                    if distance <= max_dist and (
                        best_merge is None or candidate < best_merge
                    ):
                        best_merge = candidate

            if best_merge is None:
                break

            _, _, first_index, second_index = best_merge
            clusters[first_index].update(clusters[second_index])
            del clusters[second_index]

        if len(clusters) > self.n_robots:
            reassigned = self._assign_to_k_clusters(
                tids=tids,
                distances=distances,
                positions=positions,
                cannot_link=cannot_link,
                support=support,
            )
            if reassigned is not None:
                clusters = reassigned
            else:
                clusters.sort(
                    key=lambda cluster: (
                        -sum(support.get(tid, 1) for tid in cluster),
                        min(cluster),
                    )
                )
                clusters = clusters[: self.n_robots]

        clusters.sort(key=min)

        return {
            tid: cluster_id
            for cluster_id, cluster in enumerate(clusters)
            for tid in cluster
        }

    def _find_seed_clique(self, tids, adj, support):
        """Find a mutually-incompatible seed clique of up to `n_robots` tracklets."""
        best_clique = ()
        best_score = (-1, -1)

        for start in sorted(tids, key=lambda t: (-len(adj[t]), -support.get(t, 1))):
            clique = [start]
            candidates = sorted(
                adj[start],
                key=lambda v: (-len(adj[v] & adj[start]), -support.get(v, 1)),
            )
            for cand in candidates:
                if len(clique) >= self.n_robots:
                    break
                if all(cand in adj[member] for member in clique):
                    clique.append(cand)

            score = (len(clique), min(support.get(t, 1) for t in clique))
            if score > best_score:
                best_score = score
                best_clique = tuple(clique)
                if len(best_clique) == self.n_robots and score[1] >= 100:
                    # Keep scanning other anchors only if min support is small
                    pass

        return best_clique

    def _assign_to_k_clusters(
        self, tids, distances, positions, cannot_link, support, max_steps=50000
    ):
        """Partition tracklets into `<= n_robots` conflict-free clusters using DSatur."""
        adj = {tid: set() for tid in tids}
        for first, second in cannot_link:
            if first in adj and second in adj and first != second:
                adj[first].add(second)
                adj[second].add(first)

        seed = self._find_seed_clique(tids, adj, support)
        if not seed:
            return None

        clusters = [{tid} for tid in seed]
        unassigned = set(tids) - set(seed)
        steps = 0

        def _cluster_distance(tid, cluster):
            w_sum = sum(support.get(member, 1) for member in cluster)
            return (
                sum(
                    distances[positions[tid], positions[member]]
                    * support.get(member, 1)
                    for member in cluster
                )
                / w_sum
            )

        def _backtrack():
            nonlocal steps
            if not unassigned:
                return True
            steps += 1
            if steps > max_steps:
                return False

            best_tid = None
            best_cands = None
            best_key = None

            for tid in unassigned:
                cands = []
                for c_idx, cluster in enumerate(clusters):
                    if not (adj[tid] & cluster):
                        cands.append((_cluster_distance(tid, cluster), c_idx))
                if not cands:
                    return False
                cands.sort()
                margin = (cands[1][0] - cands[0][0]) if len(cands) > 1 else float("inf")
                key = (len(cands), -margin, -support.get(tid, 1), tid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_tid = tid
                    best_cands = cands

            unassigned.remove(best_tid)
            for _, c_idx in best_cands:
                clusters[c_idx].add(best_tid)
                if _backtrack():
                    return True
                clusters[c_idx].remove(best_tid)
            unassigned.add(best_tid)
            return False

        if _backtrack():
            return clusters

        # Fallback if exact n_robots-coloring isn't possible (e.g., >n_robots false positives):
        # greedily assign highest-support tracklets to compatible clusters.
        clusters = [{tid} for tid in seed]
        for tid in sorted(
            set(tids) - set(seed), key=lambda t: (-support.get(t, 1), t)
        ):
            compatible = [
                (_cluster_distance(tid, cl), c_idx)
                for c_idx, cl in enumerate(clusters)
                if not (adj[tid] & cl)
            ]
            if compatible:
                compatible.sort()
                clusters[compatible[0][1]].add(tid)
            elif len(clusters) < self.n_robots:
                clusters.append({tid})
        return clusters
