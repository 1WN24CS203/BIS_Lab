import numpy as np
from collections import deque
from sklearn.cluster import KMeans

FUNCTIONS = {
    '+': (2, lambda a, b: a + b),
    '-': (2, lambda a, b: a - b),
    '*': (2, lambda a, b: a * b),
    'sin': (1, lambda a: np.sin(a)),
}

def evaluate_gep_chromosome(chromosome, X):
    N = X.shape[0]
    queue = deque([0])
    node_values, tree_nodes, next_idx = {}, [], 1

    while queue:
        idx = queue.popleft()
        symbol = chromosome[idx]
        if symbol in FUNCTIONS:
            arity, _ = FUNCTIONS[symbol]
            children = list(range(next_idx, next_idx + arity))
            next_idx += arity
            queue.extend(children)
            tree_nodes.append((idx, symbol, children))
        else:
            tree_nodes.append((idx, symbol, []))

    for idx, symbol, children in reversed(tree_nodes):
        if symbol in FUNCTIONS:
            node_values[idx] = FUNCTIONS[symbol][1](*[node_values[c] for c in children])
        elif symbol.startswith('x'):
            node_values[idx] = X[:, int(symbol[1:])]
        else:
            node_values[idx] = np.full(N, float(symbol))

    return node_values[0]

def fit_gep_surrogate(X_train, y_train, head_len=5, pop_size=60, generations=80):
    terminals = [f'x{i}' for i in range(X_train.shape[1])] + ['1.0', '2.0', '0.5']
    func_keys = list(FUNCTIONS.keys())
    tail_len = head_len + 1
    chrom_len = head_len + tail_len

    pop = [[np.random.choice(func_keys + terminals) for _ in range(head_len)] +
           [np.random.choice(terminals) for _ in range(tail_len)] for _ in range(pop_size)]
    best_chrom, best_mse = None, float('inf')

    for _ in range(generations):
        scores = []
        for chrom in pop:
            mse = np.mean((evaluate_gep_chromosome(chrom, X_train) - y_train) ** 2)
            scores.append(mse)
            if mse < best_mse:
                best_mse, best_chrom = mse, chrom[:]

        new_pop = [best_chrom[:]]
        while len(new_pop) < pop_size:
            i, j = np.random.choice(pop_size, 2, replace=False)
            child = (pop[i] if scores[i] < scores[j] else pop[j])[:]
            mut = np.random.randint(chrom_len)
            child[mut] = np.random.choice(func_keys + terminals if mut < head_len else terminals)
            new_pop.append(child)
        pop = new_pop

    return best_chrom

def optimize_reactor(X_logs, y_waste, bounds, n_clusters=2, opt_gens=100):
    k = min(n_clusters, len(X_logs))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_logs)
    surrogates = []
    for c in range(k):
        idx = np.where(kmeans.labels_ == c)[0]
        surrogates.append(fit_gep_surrogate(
            np.vstack([X_logs, X_logs[idx]]),
            np.concatenate([y_waste, y_waste[idx]])
        ))

    pop = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (50, len(bounds)))
    predict = lambda cand: np.mean([evaluate_gep_chromosome(s, cand) for s in surrogates], axis=0)
    fitness = predict(pop)

    for _ in range(opt_gens):
        for i in range(len(pop)):
            a, b, c = pop[np.random.choice(len(pop), 3, replace=False)]
            mutant = np.clip(a + 0.8 * (b - c), [b[0] for b in bounds], [b[1] for b in bounds])
            trial_fit = predict(mutant.reshape(1, -1))[0]
            if trial_fit < fitness[i]:
                pop[i], fitness[i] = mutant, trial_fit

    best = np.argmin(fitness)
    return pop[best], fitness[best], surrogates

if __name__ == "__main__":
    np.random.seed(42)
    print("=== CHEMICAL REACTOR WASTE OPTIMIZER (SR-DDEA) ===\n")

    n = int(input("Enter number of historical batch logs: "))
    X_logs, y_waste = [], []

    print("Enter each batch log as: Temperature(°C) Pressure(bar) Waste(kg)")
    for i in range(n):
        t, p, w = map(float, input(f"Batch {i+1}: ").split())
        X_logs.append([t, p])
        y_waste.append(w)

    t_min, t_max = map(float, input("\nEnter safe Temperature range (min max in °C): ").split())
    p_min, p_max = map(float, input("Enter safe Pressure range (min max in bar): ").split())

    X_logs = np.array(X_logs)
    y_waste = np.array(y_waste)

    # Center data around batch mean so GEP symbolic math scales cleanly
    X_mean = np.mean(X_logs, axis=0)
    X_norm = X_logs - X_mean
    bounds = [(t_min - X_mean[0], t_max - X_mean[0]),
              (p_min - X_mean[1], p_max - X_mean[1])]

    print("\nEvolving Symbolic Regression surrogates & optimizing reactor settings...")
    best_norm, min_waste, models = optimize_reactor(X_norm, y_waste, bounds)
    best_temp, best_press = best_norm + X_mean

    print("\n================ OPTIMIZATION REPORT ================")
    print(f"Historical Batches Analyzed : {n}")
    print(f"Lowest Recorded Waste       : {np.min(y_waste):.4f} kg/batch")
    print("-----------------------------------------------------")
    print(f"Optimal Temperature Setting : {best_temp:.2f} °C")
    print(f"Optimal Pressure Setting    : {best_press:.2f} bar")
    print(f"Predicted Minimum Waste     : {max(0.0, min_waste):.4f} kg/batch")
    print("=====================================================")
