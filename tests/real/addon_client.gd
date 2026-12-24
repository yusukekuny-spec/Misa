extends SceneTree
# How a Godot plugin runs Misa (docs/ADDON.md), as a script:
#   godot --headless --script addon_client.gd -- <misa.sh> <picture> <Godot project> [cancel|kill STAGE]
# "cancel" ends the job with --cancel at that stage, "kill" with OS.kill and then --cancel. The last line it prints is
# CLIENT {json}: the result line, the exit code and the longest silence.

var out_thread := Thread.new()
var err_thread := Thread.new()
var result := {}
var misa_pid := 0
var longest := 0.0
var bad_lines := 0


func _init() -> void:
	var a := OS.get_cmdline_user_args()
	var how := a[3] if a.size() > 4 else ""
	var stage := a[4] if a.size() > 4 else ""
	var p := OS.execute_with_pipe(a[0], ["--make3d", a[1], "--name", "addon", "--send", "--godot-project", a[2], "--jsonl"])
	if p.is_empty():
		print("CLIENT {\"error\": \"could not start misa.sh\"}")
		quit(1)
		return
	# both pipes must be read all the time, each in its own thread (get_line waits)
	err_thread.start(_drain.bind(p["stderr"]))
	out_thread.start(_read.bind(p["stdio"], a[0], int(p["pid"]), how, stage))
	out_thread.wait_to_finish()
	err_thread.wait_to_finish()
	while OS.is_process_running(p["pid"]):
		OS.delay_msec(50)
	print("CLIENT ", JSON.stringify({"result": result, "exit": OS.get_process_exit_code(p["pid"]), "same_pid": misa_pid == int(p["pid"]),
			"longest_silence_s": longest, "bad_lines": bad_lines}))
	quit(0)


func _drain(pipe: FileAccess) -> void:
	while pipe.is_open() and pipe.get_error() == OK:
		var line := pipe.get_line()
		if line != "":
			print("  misa: ", line)


func _read(pipe: FileAccess, misa: String, pid: int, how: String, stage: String) -> void:
	var last := Time.get_ticks_msec()
	while pipe.is_open() and pipe.get_error() == OK:
		var line := pipe.get_line()
		if line == "":
			continue
		longest = maxf(longest, (Time.get_ticks_msec() - last) / 1000.0)
		last = Time.get_ticks_msec()
		var e = JSON.parse_string(line)
		if not e is Dictionary:
			bad_lines += 1
			continue
		print("event: ", line.left(200))
		match e["event"]:
			"start":
				misa_pid = int(e["pid"])
			"result":
				result = e
			"progress":
				if how != "" and e["stage"] == stage:
					if how == "kill":
						OS.kill(pid)
						OS.delay_msec(300)
					how = ""
					OS.create_process(misa, ["--cancel"])
