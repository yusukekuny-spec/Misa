Run Misa's test kit on this PC and give me the result files. Misa is my local picture-to-3D tool, already installed here. You are the operator: the kit does the testing, you start it, watch it and report.

I approve: updating Misa to the kit's version, and downloading up to 32 GB of its 3D models from Hugging Face into the Misa folder.

1. Find the newest misa-pc-test*.zip (look in ~/Downloads, ~/Desktop and my home folder; ask me if it is not there). Unzip it into my home folder, so that ~/misa-pc-test/pc_test.py exists. If ~/misa-pc-test is already there with a run/ folder in it, keep it and go on with it.
2. Run: python3 ~/misa-pc-test/pc_test.py check
   - It finds more than one Misa: ask me which one, then add --misa FOLDER to check and start.
   - It finds none: ask me for the folder.
   - Misa is open: ask me to close it.
   Tell me in one line what it will download.
3. Run: python3 ~/misa-pc-test/pc_test.py start
   Run it from a terminal on the desktop (the speed test opens a Godot window for a few minutes). The whole run takes some
   hours; the comparison of both engines comes last and goes on where it stopped.
   It runs in the background by itself and keeps the PC awake if it can.
4. Run: python3 ~/misa-pc-test/pc_test.py wait
   Give this command a 10 minute timeout. Exit code 10 means it is still running: call wait again, until it says it finished. Don't sleep in between and don't start anything else that uses the graphics card.
5. If a step failed because of something small on this PC (no internet for a moment, disk full, Misa window open), get that fixed with me and run start again: finished steps are kept. Do that at most twice per step.
6. Look at the preview pictures of each new model (assets/pc_*/previews in the Misa folder) next to pictures/sana.png and pictures/sana_sheet.png in the kit. Write ~/misa-pc-test/run/notes.md: for each model a few plain sentences on the face, hair, hands and clothes compared with the picture, holes or floating bits, and how the walking and running pictures (*_rig_*) look. Say what you see, also when it is bad. Add the likely cause of any failed step, with the lines from its log.
7. Run: python3 ~/misa-pc-test/pc_test.py pack
8. Tell me the full paths of the misa-pc-results-*.zip files, which steps passed and failed, and that I should drop all of those zips into the Misa thread that gave me this kit.

Rules: don't edit misa.py or any file of Misa or the kit, don't install anything on the system, don't use sudo, don't delete anything, and don't upload the results anywhere yourself. If something doesn't work, a clear report of it is the result I want, not a workaround.
