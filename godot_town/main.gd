extends Node3D
## Procedural medieval town + first-person agent server for the latent-memory project.
##
## World: a meandering river with bridges where streets cross it; a street grid on both banks;
## buildings facing the streets; unique landmarks with distinct silhouettes (church, tavern,
## bakery, blacksmith, town hall, mill, market, well); houses; lamp posts and trees for scale.
## The agent collides with buildings and water. All geometry is built from primitives.
##
## Protocol (one line per request):  "reset <seed>"  |  "step <action>"  (0 left, 1 right, 2 fwd, 3 back)
## Reply: 4-byte little-endian JSON length, JSON, then SIZE*SIZE*3 RGB bytes.
## reset -> JSON {"state":..., "world":{river, roads, nodes, edges, bridges, buildings, props, ...}}
## step  -> JSON {"state":...}   state = {x, z, yaw, side (+1 east/-1 west of river), on_bridge, blocked}

var PORT := 11008          # override: godot --path godot_town -- --port 11009
const SIZE := 128
const TURN := deg_to_rad(15.0)
const STEP := 0.5
const HALF := 62.0
const RIVER_W := 6.0
const ROAD_W := 3.2
const EYE := 1.6
const R_AGENT := 0.4
const DECK_W := RIVER_W + 5.0

var server := TCPServer.new()
var peer: StreamPeerTCP
var cam: Camera3D
var sun: DirectionalLight3D
var vp: SubViewport
var town: Node3D
var rng := RandomNumberGenerator.new()
var mat_cache := {}
var grass_mat: StandardMaterial3D
var road_mat: StandardMaterial3D
var stone_mat: StandardMaterial3D
var water_mat: StandardMaterial3D

# river: x(z) = r_x + r_amp * sin(r_f * z + r_ph)
var r_x := 0.0
var r_amp := 0.0
var r_f := 0.0
var r_ph := 0.0
var nodes := []        # [Vector2]
var edges := []        # [[i, j, crosses_river]]
var bridges := []      # [{x, z}]  deck centres (decks run along x)
var blds := []         # [{type, x, z, rot, w, d, h}]
var props := []        # [{type, x, z}]
var foot := []         # collision: [{x, z, c, s, hw, hd}] oriented rects, or {x, z, r} circles
var blocked := false

const LANDMARKS := ["church", "tavern", "bakery", "blacksmith", "townhall", "mill", "market", "well"]


# ------------------------------------------------------------------ setup
func _ready():
	Engine.max_fps = 0
	var env := WorldEnvironment.new()
	var e := Environment.new()
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = Color(0.35, 0.55, 0.85)
	sm.sky_horizon_color = Color(0.75, 0.82, 0.9)
	sm.ground_horizon_color = Color(0.75, 0.82, 0.9)
	sky.sky_material = sm
	e.background_mode = Environment.BG_SKY
	e.sky = sky
	e.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	e.ambient_light_energy = 0.5
	e.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	e.fog_enabled = true                       # aerial perspective
	e.fog_light_color = Color(0.68, 0.76, 0.86)
	e.fog_density = 0.008
	e.fog_aerial_perspective = 0.35
	e.ssao_enabled = true                      # contact shadows
	e.ssao_radius = 1.5
	e.ssao_intensity = 2.0
	env.environment = e
	add_child(env)
	sun = DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 70.0
	sun.light_energy = 1.1
	add_child(sun)
	vp = SubViewport.new()                     # fixed-size offscreen render target
	vp.size = Vector2i(SIZE, SIZE)
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	vp.world_3d = get_viewport().world_3d
	add_child(vp)
	cam = Camera3D.new()
	cam.fov = 75
	cam.far = 250
	var ca := CameraAttributesPractical.new()  # mild far depth-of-field
	ca.dof_blur_far_enabled = true
	ca.dof_blur_far_distance = 45.0
	ca.dof_blur_far_transition = 25.0
	ca.dof_blur_amount = 0.015
	cam.attributes = ca
	vp.add_child(cam)
	grass_mat = textured(Color(0.33, 0.52, 0.22), 0.25, 0.08)
	road_mat = textured(Color(0.6, 0.55, 0.45), 0.5, 0.15)
	stone_mat = textured(Color(0.62, 0.6, 0.56), 0.6, 0.12)
	water_mat = StandardMaterial3D.new()
	water_mat.albedo_color = Color(0.18, 0.36, 0.62)
	water_mat.roughness = 0.15
	water_mat.metallic = 0.3
	var args := OS.get_cmdline_user_args()
	var pi := args.find("--port")
	if pi >= 0 and pi + 1 < args.size():
		PORT = int(args[pi + 1])
	server.listen(PORT, "127.0.0.1")
	build(0)
	print("READY ", PORT)


func textured(col: Color, uv: float, contrast: float) -> StandardMaterial3D:
	var n := FastNoiseLite.new()
	n.frequency = 0.08
	var t := NoiseTexture2D.new()
	t.noise = n
	t.seamless = true
	t.width = 256
	t.height = 256
	var g := Gradient.new()
	g.set_color(0, col.darkened(contrast))
	g.set_color(1, col.lightened(contrast))
	t.color_ramp = g
	var m := StandardMaterial3D.new()
	m.albedo_texture = t
	m.uv1_triplanar = true
	m.uv1_scale = Vector3(uv, uv, uv)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	return m


func col_mat(c: Color, emissive := false) -> StandardMaterial3D:
	var key := c.to_html() + str(emissive)
	if not mat_cache.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		if emissive:
			m.emission_enabled = true
			m.emission = c
			m.emission_energy_multiplier = 1.5
		mat_cache[key] = m
	return mat_cache[key]


# ------------------------------------------------------------------ mesh helpers (local coords)
func part(parent: Node3D, mesh: Mesh, pos: Vector3, mat: Material, rot := Vector3.ZERO) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	m.mesh = mesh
	m.material_override = mat
	m.position = pos
	m.rotation = rot
	parent.add_child(m)
	return m


func bx(parent: Node3D, pos: Vector3, size: Vector3, mat: Material, rot := Vector3.ZERO):
	var b := BoxMesh.new()
	b.size = size
	return part(parent, b, pos, mat, rot)


func cyl(parent: Node3D, pos: Vector3, top_r: float, bot_r: float, h: float, mat: Material, rot := Vector3.ZERO):
	var c := CylinderMesh.new()
	c.top_radius = top_r
	c.bottom_radius = bot_r
	c.height = h
	c.radial_segments = 12
	return part(parent, c, pos, mat, rot)


func prism(parent: Node3D, pos: Vector3, size: Vector3, mat: Material):
	var p := PrismMesh.new()
	p.size = size
	return part(parent, p, pos, mat)


func sphere(parent: Node3D, pos: Vector3, r: float, mat: Material):
	var s := SphereMesh.new()
	s.radius = r
	s.height = 2 * r
	s.radial_segments = 12
	s.rings = 6
	return part(parent, s, pos, mat)


func anchor(x: float, z: float, rot: float) -> Node3D:
	var n := Node3D.new()
	n.position = Vector3(x, 0, z)
	n.rotation = Vector3(0, rot, 0)
	town.add_child(n)
	return n


# ------------------------------------------------------------------ geometry queries
func river_x_at(z: float) -> float:
	return r_x + r_amp * sin(r_f * z + r_ph)


func side_of(x: float, z: float) -> int:
	return 1 if x > river_x_at(z) else -1


func on_bridge(x: float, z: float) -> bool:
	for b in bridges:
		if abs(x - b.x) < DECK_W / 2 and abs(z - b.z) < ROAD_W / 2 + 0.3:
			return true
	return false


func in_water(x: float, z: float) -> bool:
	return abs(x - river_x_at(z)) < RIVER_W / 2 + 0.3 and not on_bridge(x, z)


func seg_dist(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab := b - a
	var t: float = clamp((p - a).dot(ab) / max(ab.length_squared(), 1e-6), 0.0, 1.0)
	return p.distance_to(a + ab * t)


func near_road(p: Vector2, margin: float) -> bool:
	for e in edges:
		if seg_dist(p, nodes[e[0]], nodes[e[1]]) < ROAD_W / 2 + margin:
			return true
	return false


func collides(x: float, z: float, r: float) -> bool:
	if abs(x) > HALF or abs(z) > HALF:
		return true
	for f in foot:
		var dx: float = x - f.x
		var dz: float = z - f.z
		if f.has("r"):
			if dx * dx + dz * dz < (f.r + r) * (f.r + r):
				return true
		else:
			var lx: float = dx * f.c - dz * f.s      # into the footprint's local frame
			var lz: float = dx * f.s + dz * f.c
			if abs(lx) < f.hw + r and abs(lz) < f.hd + r:
				return true
	return false


func add_rect(x: float, z: float, rot: float, w: float, d: float):
	foot.append({"x": x, "z": z, "c": cos(rot), "s": sin(rot), "hw": w / 2, "hd": d / 2})


func lot_free(x: float, z: float, rad: float) -> bool:
	if abs(x) > HALF - rad or abs(z) > HALF - rad:
		return false
	if abs(x - river_x_at(z)) < RIVER_W / 2 + rad + 1.5:
		return false
	if near_road(Vector2(x, z), rad * 0.85):
		return false
	for b in blds:
		if Vector2(x, z).distance_to(Vector2(b.x, b.z)) < rad + max(b.w, b.d) / 2 * 0.95 + 0.6:
			return false
	return true


# ------------------------------------------------------------------ town generation
func build(seed: int):
	if town:
		town.free()
	town = Node3D.new()
	add_child(town)
	rng.seed = seed
	nodes.clear(); edges.clear(); bridges.clear(); blds.clear(); props.clear(); foot.clear()
	sun.rotation_degrees = Vector3(rng.randf_range(-60, -30), rng.randf_range(0, 360), 0)

	bx(town, Vector3(0, -0.05, 0), Vector3(320, 0.1, 320), grass_mat)
	# river
	r_x = rng.randf_range(-6, 6)
	r_amp = rng.randf_range(2.0, 5.0)
	r_f = rng.randf_range(0.035, 0.06)
	r_ph = rng.randf_range(0, TAU)
	var z := -160.0
	while z < 160.0:
		var z2 := z + 3.0
		var a := Vector2(river_x_at(z), z)
		var b := Vector2(river_x_at(z2), z2)
		var mid := (a + b) / 2
		var ang := atan2(b.x - a.x, b.y - a.y)
		bx(town, Vector3(mid.x, -0.03, mid.y), Vector3(RIVER_W, 0.1, a.distance_to(b) + 0.6), water_mat, Vector3(0, ang, 0))
		bx(town, Vector3(mid.x - RIVER_W / 2 - 0.3, 0.05, mid.y), Vector3(0.6, 0.3, a.distance_to(b) + 0.6), stone_mat, Vector3(0, ang, 0))
		bx(town, Vector3(mid.x + RIVER_W / 2 + 0.3, 0.05, mid.y), Vector3(0.6, 0.3, a.distance_to(b) + 0.6), stone_mat, Vector3(0, ang, 0))
		z = z2

	# street grid: vertical streets (along z) on each bank, horizontal streets (along x)
	var xs := [r_x - rng.randf_range(32, 40), r_x - rng.randf_range(13, 17),
		r_x + rng.randf_range(13, 17), r_x + rng.randf_range(32, 40)]
	var zs := []
	var zz := -HALF + rng.randf_range(8, 14)
	while zz < HALF - 8:
		zs.append(zz)
		zz += rng.randf_range(17, 26)
	var crossing := []                     # which horizontal streets cross the river (>= 1, usually 2)
	for i in zs.size():
		crossing.append(rng.randf() < 0.45)
	crossing[rng.randi() % zs.size()] = true
	var idx := {}
	for i in xs.size():
		for j in zs.size():
			idx[Vector2i(i, j)] = nodes.size()
			nodes.append(Vector2(xs[i] + rng.randf_range(-1.5, 1.5), zs[j] + rng.randf_range(-1.5, 1.5)))
	for i in xs.size():                    # vertical edges
		for j in zs.size() - 1:
			edges.append([idx[Vector2i(i, j)], idx[Vector2i(i, j + 1)], false])
	for j in zs.size():                    # horizontal edges
		edges.append([idx[Vector2i(0, j)], idx[Vector2i(1, j)], false])
		edges.append([idx[Vector2i(2, j)], idx[Vector2i(3, j)], false])
		if crossing[j]:
			edges.append([idx[Vector2i(1, j)], idx[Vector2i(2, j)], true])
	for e in edges:
		var a: Vector2 = nodes[e[0]]
		var b: Vector2 = nodes[e[1]]
		var mid := (a + b) / 2
		var ang := atan2(b.x - a.x, b.y - a.y)
		bx(town, Vector3(mid.x, 0.0, mid.y), Vector3(ROAD_W, 0.06, a.distance_to(b) + ROAD_W), road_mat, Vector3(0, ang, 0))
		if e[2]:
			# bridge where this street crosses the river: deck + parapets + arch
			var t := (river_x_at(mid.y) - a.x) / (b.x - a.x)
			var bp := a.lerp(b, clamp(t, 0.0, 1.0))
			var bxp := river_x_at(bp.y)
			bridges.append({"x": bxp, "z": bp.y})
			var br := anchor(bxp, bp.y, 0)
			bx(br, Vector3(0, 0.35, 0), Vector3(DECK_W, 0.3, ROAD_W + 0.6), stone_mat)
			bx(br, Vector3(0, 0.85, ROAD_W / 2 + 0.25), Vector3(DECK_W, 0.7, 0.3), stone_mat)
			bx(br, Vector3(0, 0.85, -ROAD_W / 2 - 0.25), Vector3(DECK_W, 0.7, 0.3), stone_mat)
			cyl(br, Vector3(0, -0.2, 0), RIVER_W / 2, RIVER_W / 2, ROAD_W + 0.6, stone_mat, Vector3(PI / 2, 0, 0))

	# building lots along every non-crossing street, both sides, facing the street
	var lots := []
	for e in edges:
		if e[2]:
			continue
		var a: Vector2 = nodes[e[0]]
		var b: Vector2 = nodes[e[1]]
		var dir := (b - a).normalized()
		var nrm := Vector2(-dir.y, dir.x)
		var L := a.distance_to(b)
		var s := rng.randf_range(4.0, 6.0)
		while s < L - 4.0:
			for sd in [-1, 1]:
				var w := rng.randf_range(4.5, 6.5)
				var d := rng.randf_range(4.5, 6.5)
				var c: Vector2 = a + dir * s + nrm * sd * (ROAD_W / 2 + 1.0 + d / 2)
				var face: Vector2 = -nrm * sd           # front faces the street
				lots.append({"x": c.x, "z": c.y, "rot": atan2(face.x, face.y), "w": w, "d": d})
			s += rng.randf_range(7.0, 9.5)
	lots.shuffle()

	# landmarks first (each exactly once), then houses
	var todo := LANDMARKS.duplicate()
	todo.shuffle()
	for t in todo:
		if t == "mill":
			place_mill()
			continue
		for k in lots.size():
			var L: Dictionary = lots[k]
			var big := 1.6 if t in ["church", "townhall", "market"] else 1.2
			var w: float = L.w * big
			var d: float = L.d * big
			if lot_free(L.x, L.z, max(w, d) / 2):
				place(t, L.x, L.z, L.rot, w, d)
				lots.remove_at(k)
				break
	for L in lots:
		if rng.randf() < 0.15:                 # gaps -> gardens / trees
			continue
		if lot_free(L.x, L.z, max(L.w, L.d) / 2):
			place("house", L.x, L.z, L.rot, L.w, L.d)

	# lamp posts along streets, trees in open ground
	for e in edges:
		var a: Vector2 = nodes[e[0]]
		var b: Vector2 = nodes[e[1]]
		var dir := (b - a).normalized()
		var nrm := Vector2(-dir.y, dir.x)
		var s := 3.0
		while s < a.distance_to(b) - 2.0:
			var p: Vector2 = a + dir * s + nrm * (ROAD_W / 2 + 0.4) * (1 if int(s) % 2 == 0 else -1)
			if not in_water(p.x, p.y) and not collides(p.x, p.y, 0.3):
				var lp := anchor(p.x, p.y, 0)
				cyl(lp, Vector3(0, 1.5, 0), 0.07, 0.09, 3.0, col_mat(Color(0.12, 0.12, 0.12)))
				bx(lp, Vector3(0, 3.1, 0), Vector3(0.35, 0.4, 0.35), col_mat(Color(1.0, 0.85, 0.5), true))
				props.append({"type": "lamp", "x": p.x, "z": p.y})
			s += 12.0
	for i in 40:
		var p := Vector2(rng.randf_range(-HALF + 2, HALF - 2), rng.randf_range(-HALF + 2, HALF - 2))
		if in_water(p.x, p.y) or abs(p.x - river_x_at(p.y)) < RIVER_W / 2 + 1.5 or near_road(p, 1.5) or collides(p.x, p.y, 1.5):
			continue
		var tr := anchor(p.x, p.y, 0)
		var h := rng.randf_range(2.5, 4.0)
		cyl(tr, Vector3(0, h / 2, 0), 0.18, 0.25, h, col_mat(Color(0.35, 0.24, 0.14)))
		sphere(tr, Vector3(0, h + 1.0, 0), rng.randf_range(1.4, 2.1), col_mat(Color(0.2, 0.38, 0.16).lightened(rng.randf_range(0, 0.15))))
		foot.append({"x": p.x, "z": p.y, "r": 0.35})
		props.append({"type": "tree", "x": p.x, "z": p.y})

	# spawn on a random street node
	var n0: Vector2 = nodes[rng.randi() % nodes.size()]
	cam.position = Vector3(n0.x, EYE, n0.y)
	cam.rotation = Vector3(0, rng.randf_range(0, TAU), 0)


func place_mill():
	# by the river bank, wheel in the water
	for tries in 40:
		var z := rng.randf_range(-HALF + 10, HALF - 10)
		var sd := -1 if rng.randf() < 0.5 else 1
		var x := river_x_at(z) + sd * (RIVER_W / 2 + 3.5)
		if not near_road(Vector2(x, z), 3.5) and not collides(x, z, 3.5) and abs(x) < HALF - 4:
			var rot := atan2(-sd, 0.0)          # wheel side faces the river
			place("mill", x, z, rot, 5.0, 5.0)
			return


func place(t: String, x: float, z: float, rot: float, w: float, d: float):
	var n := anchor(x, z, rot)
	var h := 3.0
	var roof_red := col_mat(Color(0.6, 0.18, 0.12))
	var dark := col_mat(Color(0.12, 0.1, 0.08))
	match t:
		"church":
			h = 6.0
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), stone_mat)
			prism(n, Vector3(0, h + 1.5, 0), Vector3(w + 0.4, 3.0, d + 0.4), col_mat(Color(0.28, 0.3, 0.34)))
			bx(n, Vector3(0, 6.0, -d / 2 + 1.6), Vector3(3.2, 12.0, 3.2), stone_mat)
			cyl(n, Vector3(0, 14.5, -d / 2 + 1.6), 0.0, 2.3, 5.0, col_mat(Color(0.28, 0.3, 0.34)))
			bx(n, Vector3(0, 1.4, d / 2 + 0.05), Vector3(1.6, 2.8, 0.1), dark)
		"tavern":
			h = 6.0
			bx(n, Vector3(0, 1.5, 0), Vector3(w, 3.0, d), col_mat(Color(0.82, 0.76, 0.6)))
			bx(n, Vector3(0, 4.5, 0), Vector3(w + 0.5, 3.0, d + 0.5), col_mat(Color(0.42, 0.26, 0.14)))
			prism(n, Vector3(0, 7.2, 0), Vector3(w + 0.9, 2.4, d + 0.9), col_mat(Color(0.38, 0.22, 0.12)))
			bx(n, Vector3(w / 2 - 0.6, 1.6, d / 2 + 1.1), Vector3(0.15, 3.2, 0.15), dark)
			bx(n, Vector3(w / 2 - 0.6, 2.6, d / 2 + 1.1), Vector3(0.12, 0.9, 1.4), col_mat(Color(0.9, 0.7, 0.15)))
			cyl(n, Vector3(-w / 2 + 0.8, 0.5, d / 2 + 0.7), 0.4, 0.4, 1.0, col_mat(Color(0.45, 0.3, 0.15)))
			cyl(n, Vector3(-w / 2 + 1.8, 0.5, d / 2 + 0.7), 0.4, 0.4, 1.0, col_mat(Color(0.45, 0.3, 0.15)))
			bx(n, Vector3(0, 1.2, d / 2 + 0.05), Vector3(1.4, 2.4, 0.1), dark)
		"bakery":
			h = 3.5
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), col_mat(Color(0.86, 0.66, 0.38)))
			prism(n, Vector3(0, h + 1.1, 0), Vector3(w + 0.4, 2.2, d + 0.4), roof_red)
			bx(n, Vector3(w / 4, h + 2.2, -d / 4), Vector3(0.8, 3.0, 0.8), col_mat(Color(0.5, 0.3, 0.25)))
			sphere(n, Vector3(w / 2 + 1.3, 0.1, 0), 1.3, col_mat(Color(0.72, 0.42, 0.28)))
			bx(n, Vector3(0, 1.1, d / 2 + 0.05), Vector3(1.2, 2.2, 0.1), dark)
			add_rect(x + cos(rot) * (w / 2 + 1.3), z - sin(rot) * (w / 2 + 1.3), rot, 2.6, 2.6)
		"blacksmith":
			h = 3.2
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), col_mat(Color(0.3, 0.3, 0.32)))
			prism(n, Vector3(0, h + 0.9, 0), Vector3(w + 0.4, 1.8, d + 0.4), col_mat(Color(0.2, 0.2, 0.22)))
			bx(n, Vector3(w / 2 + 1.6, 2.8, 0), Vector3(3.2, 0.2, d), col_mat(Color(0.35, 0.25, 0.15)))
			bx(n, Vector3(w / 2 + 3.0, 1.4, d / 2 - 0.3), Vector3(0.2, 2.8, 0.2), dark)
			bx(n, Vector3(w / 2 + 3.0, 1.4, -d / 2 + 0.3), Vector3(0.2, 2.8, 0.2), dark)
			bx(n, Vector3(w / 2 + 1.5, 0.45, 0.6), Vector3(0.8, 0.5, 0.4), col_mat(Color(0.1, 0.1, 0.1)))
			bx(n, Vector3(w / 2 + 1.2, 0.5, -1.0), Vector3(1.0, 1.0, 1.0), col_mat(Color(1.0, 0.45, 0.1), true))
			bx(n, Vector3(-w / 4, h + 2.5, 0), Vector3(0.7, 4.0, 0.7), dark)
			add_rect(x + cos(rot) * (w / 2 + 1.6), z - sin(rot) * (w / 2 + 1.6), rot, 3.2, d)
		"townhall":
			h = 6.5
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), col_mat(Color(0.88, 0.85, 0.76)))
			prism(n, Vector3(0, h + 1.6, 0), Vector3(w + 0.4, 3.2, d + 0.4), col_mat(Color(0.22, 0.26, 0.38)))
			bx(n, Vector3(0, h + 3.6, 0), Vector3(2.2, 4.0, 2.2), col_mat(Color(0.88, 0.85, 0.76)))
			cyl(n, Vector3(0, h + 7.0, 0), 0.0, 1.7, 2.8, col_mat(Color(0.22, 0.26, 0.38)))
			cyl(n, Vector3(0, h + 4.2, 1.12), 0.7, 0.7, 0.05, col_mat(Color(0.95, 0.95, 0.9)), Vector3(PI / 2, 0, 0))
			bx(n, Vector3(0, 1.6, d / 2 + 0.05), Vector3(2.2, 3.2, 0.1), dark)
		"mill":
			h = 4.5
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), col_mat(Color(0.9, 0.88, 0.82)))
			prism(n, Vector3(0, h + 1.2, 0), Vector3(w + 0.4, 2.4, d + 0.4), col_mat(Color(0.4, 0.26, 0.15)))
			cyl(n, Vector3(0, 2.0, d / 2 + 1.0), 2.4, 2.4, 0.6, col_mat(Color(0.38, 0.26, 0.14)), Vector3(PI / 2, 0, 0))
		"market":
			h = 2.6
			bx(n, Vector3(0, 0.02, 0), Vector3(w, 0.04, d), stone_mat)
			var cols := [Color(0.8, 0.15, 0.15), Color(0.15, 0.35, 0.8), Color(0.9, 0.75, 0.15), Color(0.2, 0.6, 0.25)]
			for i in 4:
				var p := Vector3((i % 2 - 0.5) * w * 0.5, 0, (int(i / 2) - 0.5) * d * 0.5)
				bx(n, p + Vector3(0, 0.5, 0), Vector3(2.0, 1.0, 1.2), col_mat(Color(0.5, 0.35, 0.2)))
				bx(n, p + Vector3(0, 2.3, 0), Vector3(2.6, 0.12, 1.8), col_mat(cols[i]), Vector3(0.25, 0, 0))
				for c in [Vector2(-1.1, -0.7), Vector2(1.1, -0.7), Vector2(-1.1, 0.7), Vector2(1.1, 0.7)]:
					bx(n, p + Vector3(c.x, 1.15, c.y), Vector3(0.1, 2.3, 0.1), dark)
			blds.append({"type": t, "x": x, "z": z, "rot": rot, "w": w, "d": d, "h": h})
			for i in 4:                             # stalls block, the plaza between them does not
				var lx := (i % 2 - 0.5) * w * 0.5
				var lz := (int(i / 2) - 0.5) * d * 0.5
				add_rect(x + cos(rot) * lx + sin(rot) * lz, z - sin(rot) * lx + cos(rot) * lz, rot, 2.2, 1.4)
			return
		"well":
			h = 2.6
			cyl(n, Vector3(0, 0.45, 0), 1.0, 1.0, 0.9, stone_mat)
			cyl(n, Vector3(0, 0.88, 0), 0.8, 0.8, 0.05, water_mat)
			bx(n, Vector3(-0.9, 1.3, 0), Vector3(0.15, 2.0, 0.15), dark)
			bx(n, Vector3(0.9, 1.3, 0), Vector3(0.15, 2.0, 0.15), dark)
			prism(n, Vector3(0, 2.55, 0), Vector3(2.4, 0.8, 1.4), roof_red)
			blds.append({"type": t, "x": x, "z": z, "rot": rot, "w": 2.2, "d": 2.2, "h": h})
			foot.append({"x": x, "z": z, "r": 1.1})
			return
		_:  # house
			var walls := [Color(0.92, 0.9, 0.82), Color(0.8, 0.72, 0.55), Color(0.62, 0.46, 0.3), Color(0.86, 0.72, 0.66)]
			var roofs := [Color(0.6, 0.18, 0.12), Color(0.42, 0.26, 0.15), Color(0.3, 0.32, 0.36)]
			h = 3.0 if rng.randf() < 0.55 else 5.5
			bx(n, Vector3(0, h / 2, 0), Vector3(w, h, d), col_mat(walls[rng.randi() % walls.size()]))
			prism(n, Vector3(0, h + 1.0, 0), Vector3(w + 0.4, 2.0, d + 0.4), col_mat(roofs[rng.randi() % roofs.size()]))
			bx(n, Vector3(0, 1.0, d / 2 + 0.05), Vector3(1.0, 2.0, 0.1), dark)
			for wx in [-w / 3, w / 3]:
				bx(n, Vector3(wx, h - 1.2, d / 2 + 0.05), Vector3(0.7, 0.7, 0.1), col_mat(Color(0.15, 0.17, 0.2)))
	blds.append({"type": t, "x": x, "z": z, "rot": rot, "w": w, "d": d, "h": h})
	add_rect(x, z, rot, w, d)


# ------------------------------------------------------------------ agent + protocol
func state() -> Dictionary:
	var p := cam.position
	return {"x": p.x, "z": p.z, "yaw": cam.rotation.y, "side": side_of(p.x, p.z),
		"on_bridge": on_bridge(p.x, p.z), "blocked": blocked}


func world() -> Dictionary:
	var rv := []
	var z := -HALF
	while z <= HALF:
		rv.append([river_x_at(z), z])
		z += 2.0
	var nd := []
	for n in nodes:
		nd.append([n.x, n.y])
	return {"half": HALF, "river_w": RIVER_W, "road_w": ROAD_W, "river": rv, "nodes": nd, "edges": edges,
		"bridges": bridges, "buildings": blds, "props": props}


func try_move(v: Vector3):
	var np := cam.position + v
	blocked = collides(np.x, np.z, R_AGENT) or in_water(np.x, np.z)
	if not blocked:
		cam.position = np
		cam.position.y = EYE + (0.5 if on_bridge(np.x, np.z) else 0.0)


func _process(_dt):
	if peer == null and server.is_connection_available():
		peer = server.take_connection()
		peer.set_no_delay(true)
	if peer == null:
		return
	peer.poll()
	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		peer = null
		return
	if peer.get_available_bytes() <= 0:
		return
	var line := peer.get_utf8_string(peer.get_available_bytes()).strip_edges()
	var parts := line.split(" ")
	var out := {}
	if parts[0] == "reset":
		build(int(parts[1]))
		blocked = false
		out["world"] = world()
	elif parts[0] == "step":
		var a := int(parts[1])
		blocked = false
		if a == 0: cam.rotate_y(TURN)
		elif a == 1: cam.rotate_y(-TURN)
		elif a == 2: try_move(-cam.global_transform.basis.z * STEP)
		elif a == 3: try_move(cam.global_transform.basis.z * STEP)
	out["state"] = state()
	await RenderingServer.frame_post_draw
	var img := vp.get_texture().get_image()
	img.convert(Image.FORMAT_RGB8)
	var js := JSON.stringify(out).to_utf8_buffer()
	var hdr := PackedByteArray()
	hdr.resize(4)
	hdr.encode_u32(0, js.size())
	peer.put_data(hdr + js + img.get_data())
