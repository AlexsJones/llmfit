# Cluster Plan recording: press K in the TUI to rank a model family against a
# saved cluster and see which GPUs its layout occupies.
# Render with: scripts/record_cluster_demo.sh
#
# Story (~45s): the Cluster Plan page -> / search for a family in the list
# -> ranked variants beside the per-node GPU grid -> Tab to a setting and
# change it with the arrows -> m lays the family out as replicas -> a adds
# a second and third model to share the GPUs -> raise one model's replicas.
#
# Setup is hidden. It points the config directory at a throwaway home and
# copies in assets/cluster-demo.toml (a 8 x 8 B200 pool with some GPUs held
# by other pods, so the grid shows free, held and in-shard cells).

Output cluster.gif
Output cluster-plan.png

Set Shell "bash"
Set FontSize 14
Set Width 1560
Set Height 860
Set Padding 12
Set Framerate 24
Set TypingSpeed 80ms
Set Theme "Catppuccin Mocha"
Set CursorBlink false

Hide
Type "export HOME=$PWD/home XDG_CONFIG_HOME=$PWD/home/.config && mkdir -p $HOME/Library/Application\ Support/llmfit $XDG_CONFIG_HOME/llmfit && cp cluster-demo.toml $HOME/Library/Application\ Support/llmfit/cluster.toml && cp cluster-demo.toml $XDG_CONFIG_HOME/llmfit/cluster.toml && clear && llmfit" Enter
Sleep 4s
Type "K"
Sleep 2s
Show

# The Cluster Plan page. No model yet, so it shows the hint.
Sleep 2s
Screenshot cluster-plan-empty.png

# Search for a family: the list narrows on every key.
Type "/"
Sleep 500ms
Type "glm53"
Sleep 2s
Screenshot cluster-plan-picker.png
Enter
Sleep 2500ms
Screenshot cluster-plan.png

# Move through the ranked variants.
Type "j"
Sleep 600ms
Type "j"
Sleep 600ms
Type "k"
Sleep 300ms
Type "k"
Sleep 1s

# Tab to the nodes setting and change it with the arrows.
Tab
Sleep 300ms
Tab
Sleep 300ms
Tab
Sleep 300ms
Tab
Sleep 800ms
Left
Sleep 800ms
Left
Sleep 1500ms
Right
Sleep 800ms
Right
Sleep 1500ms

# Lay the family out as replicas: each variant at the narrowest group that
# holds it on one node, every replica numbered on its own GPUs.
Type "m"
Sleep 3s
Screenshot cluster-replicas.png

# A 4-bit variant fits 4 GPUs, so more replicas pack onto the same nodes.
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 3s
Screenshot cluster-replicas-4bit.png
Type "k"
Sleep 200ms
Type "k"
Sleep 200ms
Type "k"
Sleep 200ms
Type "k"
Sleep 200ms
Type "k"
Sleep 1s

# Add a second model to share the GPUs, then a third.
Type "a"
Sleep 500ms
Type "gemma327b"
Sleep 1500ms
Enter
Sleep 3s
Type "a"
Sleep 500ms
Type "gptoss120"
Sleep 1500ms
Enter
Sleep 3s

# The settings now belong to the selected model: raise its replicas.
Tab
Sleep 800ms
Right
Sleep 800ms
Right
Sleep 800ms
Right
Sleep 3s
Screenshot cluster-plan-several.png

Type "q"
Sleep 1s
