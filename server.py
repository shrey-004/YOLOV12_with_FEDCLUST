import flwr as fl
import numpy as np
from sklearn.cluster import KMeans
from logging import INFO
from flwr.common.logger import log
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy.aggregate import aggregate

NUM_CLUSTERS = 2  # Define the number of clusters

# Helper functions for parameter manipulation
def flatten_params(parameters: List[np.ndarray]) -> np.ndarray:
    """Flattens a list of NumPy arrays into a single 1D array."""
    return np.concatenate([p.flatten() for p in parameters])

def subtract_params(a: List[np.ndarray], b: List[np.ndarray]) -> List[np.ndarray]:
    """Subtracts two lists of NumPy arrays element-wise."""
    return [x - y for x, y in zip(a, b)]

def add_params(a: List[np.ndarray], b: List[np.ndarray]) -> List[np.ndarray]:
    """Adds two lists of NumPy arrays element-wise."""
    return [x + y for x, y in zip(a, b)]

def get_total_samples(results: List[Tuple[ClientProxy, fl.common.FitRes]]) -> int:
    """Calculates the total number of samples from all clients."""
    return sum(fit_res.num_examples for _, fit_res in results)

class FedClust(fl.server.strategy.FedAvg):
    """
    Federated Clustering (FedClust) strategy.
    
    This strategy first clusters the client model updates using K-Means
    and then aggregates the updates within each cluster. The final global
    model is a weighted average of the aggregated cluster models.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        log(INFO, f"FedClust Strategy Initialized: K={NUM_CLUSTERS}")

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.FitRes]],
        failures: List[Union[Tuple[ClientProxy, fl.common.FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Union[bool, bytes, float, int, str]]]:
        
        if not results:
            return None, {}

        # Get initial model parameters from the beginning of the round
        if self.initial_parameters is None:
            log(INFO, "FedClust: No initial parameters. Falling back to FedAvg.")
            return super().aggregate_fit(server_round, results, failures)
        
        initial_params_ndarrays = parameters_to_ndarrays(self.initial_parameters)
        
        # 1. Calculate model deltas (updates) and flatten them
        ## FedClust Change: Instead of using weights directly, we cluster the updates.
        client_updates = []
        client_samples = []
        for _, fit_res in results:
            params = parameters_to_ndarrays(fit_res.parameters)
            delta = subtract_params(params, initial_params_ndarrays)
            client_updates.append(delta)
            client_samples.append(fit_res.num_examples)

        flattened_updates = [flatten_params(delta) for delta in client_updates]

        # 2. Cluster the flattened updates
        ## FedClust Change: Use K-Means to find clusters of clients.
        if len(flattened_updates) < NUM_CLUSTERS:
            log(INFO, "Not enough clients for clustering. Falling back to FedAvg.")
            return super().aggregate_fit(server_round, results, failures)

        kmeans = KMeans(n_clusters=NUM_CLUSTERS, n_init='auto', random_state=42)
        cluster_labels = kmeans.fit_predict(flattened_updates)
        log(INFO, f"Client cluster assignments: {cluster_labels}")

        # 3. Aggregate updates within each cluster
        ## FedClust Change: Average models within each cluster separately.
        cluster_updates_agg = []
        cluster_samples_total = []
        for i in range(NUM_CLUSTERS):
            # Get deltas and sample sizes for clients in the current cluster
            cluster_deltas = [client_updates[j] for j, label in enumerate(cluster_labels) if label == i]
            cluster_num_examples = [client_samples[j] for j, label in enumerate(cluster_labels) if label == i]
            
            if not cluster_deltas:
                continue # Skip empty clusters

            # Aggregate the deltas within the cluster (weighted average)
            aggregated_delta = aggregate(list(zip(cluster_deltas, cluster_num_examples)))
            cluster_updates_agg.append(aggregated_delta)
            cluster_samples_total.append(sum(cluster_num_examples))

        # 4. Weighted average of the cluster-aggregated updates
        ## FedClust Change: The final update is an average of cluster averages.
        total_samples = sum(cluster_samples_total)
        weighted_deltas = [
            [layer * (samples / total_samples) for layer in delta]
            for delta, samples in zip(cluster_updates_agg, cluster_samples_total)
        ]
        
        # Sum the weighted deltas to get the final global delta
        final_delta = [np.sum(layers, axis=0) for layers in zip(*weighted_deltas)]
        
        # 5. Apply the final delta to the initial model
        new_global_params = add_params(initial_params_ndarrays, final_delta)

        return ndarrays_to_parameters(new_global_params), {}


# Start Flower server
fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=3),
    strategy=FedClust(
        # These are FedAvg parameters that FedClust inherits
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
    ),
)