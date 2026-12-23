from v2_common import *

A = "Silver Crimson Quiet Lucky Hidden Broken Gentle Royal Velvet Ancient Brave Electric Lonely Wild Secret Tiny Giant Mystic Sleepy Cosmic Rusty Happy Northern Hollow Bright Sour Local Final Purple Green Yellow White Black Pink Copper Frosty Dusty Noisy Clever Stubborn Curious Hungry Grumpy Polite Famous Forgotten Invisible Impossible Dangerous Delicious Wonderful Official Annual Weekly Emergency Temporary Eastern Southern Western Little Old Young Heavy Warm Cold Soft Sharp Sweet Salty Spicy Crispy Smoky Burning Flying Dancing Singing Running Smiling Whispering Wandering Handmade Organic Vintage Modern Digital Magnetic Tropical Arctic Lunar Solar".split()
N = "Lantern Garage Orchard Station Market Library Theater Pharmacy Museum Kitchen Laundry Castle River Mountain Rabbit Falcon Whale Tiger Penguin Engine Mirror Candle Pirate Knight Princess Robot Planet Comet Thunder Rainbow Pepper Butter Noodle Honey Cherry Lemon Pumpkin Cookie Guitar Piano Compass Anchor Ticket Letter Pillow Blanket Hammer Bridge Village Desert Valley Winter Summer Autumn Sunday Friday Morning Evening Journey Promise Danger Victory Freedom Silence Breakfast Dinner Holiday Squirrel Dolphin Octopus Hedgehog Elephant Giraffe Raven Sparrow Butterfly Spider Dragonfly Mushroom Strawberry Blueberry Pancake Sandwich Biscuit Cheese Tomato Potato Garlic Cinnamon Chocolate Vanilla Telescope Microscope Bicycle Airplane Submarine Helicopter Tractor Workshop Hospital Academy Embassy Aquarium Greenhouse Basement Elevator Staircase Chimney Window Curtain Carpet Wizardry Alchemy Mystery Adventure Expedition Symphony Orchestra Festival Carnival Tournament Championship Gravity Horizon Volcano Glacier Waterfall Meadow Lagoon Peninsula Archive Laboratory Blacksmith Carpenter Gardener Astronaut Detective Musician Champion Neighbor Stranger Grandma Captain Wolf Bear Moose Fish Bird Star Cloud Storm Snow Fire Stone Glass Paper Clocktower Keyhole Teapot Backpack Notebook Pencil Envelope Suitcase Raincoat Sunflower Dandelion Cactus Bamboo Lavender".split()
V = "Open Push Pull Knock Ring Follow Remember Forget Bring Return Borrow Protect Repair Discover Collect Water Paint Polish Unlock Deliver Rescue Celebrate Imagine Believe Listen Breathe Travel Dream".split()
F = "Please {v} the {n}|Do not {v} the {n}|Welcome to {a} {n}|{a} {n}|{a} {n}|{n} and {n2}|The {a} {n}|Return of the {a} {n}|{n} for sale|No {n} allowed|Closed on {n}|{num} {n}s left|Meet me at the {n}|The {n} under the {n2}|{a} {n} Festival|I love my {n}|Where is my {n}?|Free {n} inside|{n} {num}|Lost {n}: call {num}|Keep calm and {v} the {n}|{n}|{a} {n} & {n2}|{v} your {n}|{v}, {v2}, {v3}|Warning: {a} {n}|Never {v} a {a} {n}|{n} of the {a} {n2}|{a} {n} Company|My {n} is too {a}|{num} {a} {n}s".split(
    "|"
)
PL = "a wooden sign on a door|a shop sign above a store entrance|a neon sign on a brick wall|a road sign beside a road|a white mug on a desk|a mug on a wooden table by a window|a closed book on a table, with the title|a leather book on a shelf, with the title|a paper note on a corkboard|a handwritten note on a fridge|a handwritten letter on a desk|a travel poster of a city|a travel poster of an island|a movie poster on a wall|an old computer screen|a stone sign in a garden|a carved stone in a forest|a chalkboard on a wall|a cardboard box on the floor|a t-shirt on a hanger|a banner over a street|a train station sign|a glass bottle with a label|a tin can with a label|a metal plate on a door|a flag on a pole|a cake with icing letters|a newspaper headline|a cloth bag|a wall with graffiti|a street sign at night|a billboard at sunset|a chocolate box|a wooden crate in a warehouse|a ship hull|a rusty warning sign on a fence|a hot air balloon|a cafe window with painted letters".split(
    "|"
)
PEO = [
    "a woman in a winter coat holding a sign",
    "an old man in a suit holding a cardboard sign",
    "a woman in a kimono holding a paper scroll",
    "a man in a hoodie, printed on the hoodie",
    "a robot holding a sign",
    "a knight in full armor holding a banner",
]
r = random.Random(11)
it = []
seen = set()
while len(it) < 520:
    w = lambda L: r.choice(L)
    t = w(F).format(n=w(N), n2=w(N), a=w(A), v=w(V), v2=w(V).lower(), v3=w(V).lower(), num=r.randint(2, 999))
    k = r.random()
    t = t.upper() if k < 0.25 else (t[0] + t[1:].lower() if k < 0.45 else t)
    if set(norm(t).split()) & BAN or norm(t) in seen:
        continue
    seen.add(norm(t))
    peo = r.random() < 0.12
    pl = w(PEO) if peo else w(PL)
    link = " " if pl.endswith("title") else w([" with the text ", " with the text ", " that says "])
    it.append(dict(i=len(it), text=t, cap=("" if peo else "no humans, ") + pl + link + f'"{t}"'))
bad = re.compile("swimsuit|barefoot|child|lying|skirt|closed eyes|from below|blush|apron|small|young")
RG = [x if x.startswith(Q) else Q + x for x in corpus(500, 77) if not bad.search(x)][:70]
SC = "a quiet mountain village|a messy desk with a lamp|a cozy bedroom at night|a harbor with boats|a field of sunflowers|a stormy sea|a futuristic city street|an old library|a bowl of ramen|a castle on a cliff|a snowy forest|a greenhouse full of plants|a train crossing a bridge|a fox sleeping on moss|a desert at dawn|a kitchen with morning light|a dragon over mountains|a vase of flowers|a rainy alley|an abandoned factory|a blue mug on a table|a blank wooden sign in a field|a stack of closed books|a dark cave with crystals|a sailing ship|an empty classroom".split(
    "|"
)
RG += [Q + "no humans, " + x for x in SC]
json.dump(it, open(O + "/items.json", "w"), indent=0)
json.dump(RG, open(O + "/reg.json", "w"), indent=0)
print("CHK items", len(it), "reg", len(RG), [x["text"] for x in it[:12]], flush=True)
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = [e(Q + x["cap"]) for x in it]
    CR = [e(x) for x in RG]
    ng = e(NEG)
    m = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    t0 = time.time()
    k = 0
    for fs, cs, b in (("reg", CR, 9000), ("raw", C, 5000)):
        for i, cd in enumerate(cs):
            f = f"{O}/{fs}/{i:04d}.png"
            if os.path.exists(f):
                continue
            lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
            save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, b + i), 18, 4.5, "euler", "normal", cd, ng, lat, seed=b + i), f)
            k += 1
            if k % 50 == 0:
                print("CHK", k, round((time.time() - t0) / k, 2), "s/img", flush=True)
print("CHK gen done", round(time.time() - t0), "s")
