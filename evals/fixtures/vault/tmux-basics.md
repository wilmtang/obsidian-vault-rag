# tmux Basics

tmux is a terminal multiplexer: it keeps shell sessions alive on a server so they
survive a disconnect, and lets one terminal drive many. Every command starts with
the **prefix**, `Ctrl-b` by default.

A session holds windows, and each window can be split into **panes**. `prefix %`
splits the current pane vertically, `prefix "` splits it horizontally, and
`prefix arrow` moves focus between panes. `prefix c` opens a new window and
`prefix d` detaches the session so it keeps running in the background.

Reattach later with `tmux attach -t name`. Because the server process outlives the
client, a long build or SSH session continues even after the network drops.
