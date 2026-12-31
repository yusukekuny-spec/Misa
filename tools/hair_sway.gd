extends Node
## Lets the bones of tools/hair_sway.py swing. Godot 4.4 or later.
## Put this script on a Node anywhere in the character's scene, or call HairSway.add(skeleton) from your own code.
## After moving the character to another place in one go, call reset() so that the tail does not whip.

@export var prefix = "Hair_"
@export_range(0,10) var stiffness = 3.0
@export_range(0,1) var drag = .4
@export_range(0,2) var gravity = .0      ## 0 keeps the sculpted shape at rest
@export var radius = .03                 ## of the tail, for collisions

var simulator

func _ready():
    var from = owner if owner else get_parent()
    var found = [from] if from is Skeleton3D else from.find_children("*","Skeleton3D",true,false)
    for skeleton in found:
        simulator = add(skeleton,prefix,stiffness,drag,gravity,radius)
        if simulator:
            return
    push_warning("No skeleton with bones called %s1, %s2 ..." % [prefix,prefix])

func reset():
    if simulator:
        simulator.reset()

static func add(skeleton, prefix = "Hair_", stiffness = 3.0, drag = .4, gravity = .0, radius = .03):
    var count = 0
    while skeleton.find_bone(prefix + str(count + 1)) >= 0:
        count += 1
    if count < 2:
        return null
    var simulator = SpringBoneSimulator3D.new()
    simulator.name = "HairSway"
    skeleton.add_child(simulator)
    simulator.set_setting_count(1)
    simulator.set_root_bone_name(0,prefix + "1")
    simulator.set_end_bone_name(0,prefix + str(count))
    var first = skeleton.get_bone_global_rest(skeleton.find_bone(prefix + str(count - 1))).origin
    var last = skeleton.get_bone_global_rest(skeleton.find_bone(prefix + str(count))).origin
    simulator.set_extend_end_bone(0,true)
    simulator.set_end_bone_direction(0,SkeletonModifier3D.BONE_DIRECTION_PLUS_Y)
    simulator.set_end_bone_length(0,first.distance_to(last))
    simulator.set_stiffness(0,stiffness)
    simulator.set_drag(0,drag)
    simulator.set_gravity(0,gravity)
    simulator.set_radius(0,radius)
    # Neck and chest push the tail away. Each is as thick as it can be without touching the tail at rest.
    for pair in [["Neck","Head",.07],["Chest","Neck",.13],["Spine","Chest",.13]]:
        var a = skeleton.find_bone(pair[0])
        var b = skeleton.find_bone(pair[1])
        if a < 0 or b < 0:
            continue
        var rest = skeleton.get_bone_global_rest(a)
        var p = rest.origin
        var q = skeleton.get_bone_global_rest(b).origin
        var free = pair[2]
        for i in count + 1:
            var joint = skeleton.get_bone_global_rest(skeleton.find_bone(prefix + str(mini(i + 1,count)))).origin
            if i == count:
                joint += (last - first)
            free = minf(free,joint.distance_to(Geometry3D.get_closest_point_to_segment(joint,p,q)) - radius - .003)
        if free < .02:
            continue
        var shape = SpringBoneCollisionCapsule3D.new()
        shape.name = "Hair_against_" + pair[0]
        simulator.add_child(shape)
        shape.set_bone_name(pair[0])
        shape.radius = free
        shape.height = p.distance_to(q) + 2*free
        var to = (rest.affine_inverse() * q)
        shape.position_offset = to / 2
        shape.rotation_offset = Quaternion(Vector3.UP,to.normalized())
    simulator.set_enable_all_child_collisions(0,true)
    return simulator
