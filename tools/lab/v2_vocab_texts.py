# 12 texts made of training words, same prompts as the exam
T = (
    "Copper Dolphin Club|WARNING: NOISY OCTOPUS|Protected Biscuit|The Gardener's Telescope|Return the bicycle on Friday|Discover the Frozen Volcano|Smoky pancake and cheese|Lunar Orchestra Club|Stubborn Astronaut|Hidden Lagoon|Submarine Four to Peninsula|Wonderful Grandma".replace(
        "Protected Biscuit", "Collect the Biscuit"
    )
    .replace("Frozen Volcano", "Arctic Volcano")
    .replace("Submarine Four to Peninsula", "Submarine and Peninsula")
    .split("|")
)
