# Kubernetes Pods

A pod is the smallest deployable unit in Kubernetes. It wraps one or more
containers that share a network namespace and storage volumes, so containers in the
same pod reach each other over `localhost`.

Pods are ephemeral: you rarely create them directly. A Deployment manages a
ReplicaSet, which keeps a desired number of identical pods running and replaces any
that die or get evicted. A Service gives that shifting set of pods a stable virtual
IP and DNS name so clients do not chase individual pod addresses.

Each pod gets its own cluster IP. Resource requests and limits declared on a pod's
containers drive how the scheduler places it onto a node.
