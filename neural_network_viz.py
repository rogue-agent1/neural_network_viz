#!/usr/bin/env python3
"""neural_network_viz — ASCII neural network architecture visualizer. Zero deps."""

def visualize_network(layers, activations=None, title="Neural Network"):
    max_neurons = max(layers)
    width = len(layers) * 12
    print(f"\n  {title}")
    print(f"  {'=' * (width + 5)}\n")
    # Draw layers
    for row in range(max_neurons):
        line = ""
        for i, size in enumerate(layers):
            offset = (max_neurons - size) // 2
            if offset <= row < offset + size:
                neuron_idx = row - offset
                if activations and i < len(activations) and neuron_idx < len(activations[i]):
                    val = activations[i][neuron_idx]
                    if val > 0.7: ch = "( ● )"
                    elif val > 0.3: ch = "( ◐ )"
                    else: ch = "( ○ )"
                else:
                    ch = "( ○ )"
                line += f"  {ch}  "
                if i < len(layers) - 1:
                    line += "──"
                else:
                    line += "  "
            else:
                line += "         "
                if i < len(layers) - 1:
                    line += "  "
        print(f"  {line}")
    # Labels
    label_line = ""
    for i, size in enumerate(layers):
        act = ""
        if activations and i < len(activations):
            act = f"\n          "
        name = "Input" if i == 0 else "Output" if i == len(layers)-1 else f"Hidden{i}"
        label_line += f"  {name:^7}  "
        if i < len(layers) - 1:
            label_line += "  "
    print(f"\n  {label_line}")
    print(f"  Layers: {' → '.join(str(s) for s in layers)}")
    total_params = sum(layers[i] * layers[i+1] + layers[i+1] for i in range(len(layers)-1))
    print(f"  Parameters: {total_params:,}")

def layer_table(layers, names=None):
    print(f"\n  {'Layer':<15} {'Shape':<15} {'Params':<10} {'Output':<10}")
    print(f"  {'─'*50}")
    total = 0
    for i in range(len(layers)-1):
        name = names[i] if names and i < len(names) else f"Dense_{i+1}"
        params = layers[i] * layers[i+1] + layers[i+1]
        total += params
        print(f"  {name:<15} ({layers[i]},{layers[i+1]}){'':>5} {params:<10} {layers[i+1]:<10}")
    print(f"  {'─'*50}")
    print(f"  {'Total':<15} {'':>15} {total:<10}")

def main():
    # Classic architectures
    visualize_network([4, 6, 4, 2], title="Classifier (4-6-4-2)")
    layer_table([4, 6, 4, 2], ["Input→H1", "H1→H2", "H2→Output"])

    visualize_network([3, 5, 5, 1],
        activations=[[0.8, 0.2, 0.9], [0.1, 0.7, 0.3, 0.9, 0.5], [0.4, 0.8, 0.2, 0.6, 0.9], [0.7]],
        title="Regression (3-5-5-1) with activations")

if __name__ == "__main__":
    main()
