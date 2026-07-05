# Docker Networking

By default a container joins the `bridge` network. Docker creates a virtual bridge
interface on the host, and each container gets its own network namespace with a
veth pair connecting it to that bridge. Containers on the same bridge can reach one
another by IP.

A user-defined bridge network adds automatic DNS: containers can resolve each other
by name instead of by IP, which is why Compose puts services on a shared user
network. Publishing a port with `-p 8080:80` adds a NAT rule so traffic to the host
port is forwarded into the container.

The `host` network mode skips the namespace entirely and shares the host stack,
while `none` gives a container no connectivity at all.
