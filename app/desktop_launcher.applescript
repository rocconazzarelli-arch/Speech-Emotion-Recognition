-- Speech Emotion Recognition - macOS launcher (stay-open applet).
-- Built by scripts/install_desktop_app.sh, twice:
--   "Speech Emotion Recognition.app"  (widgetMode 0): opens the full web app in the default browser;
--   "Speech Emotion Widget.app"       (widgetMode 1): opens only the compact live widget (microphone signal +
--                                      emotion of this instant) in a small Chrome app window.
-- Double-click: starts the SER server if it is not already running (the two apps share it), then opens the page.
-- Quit the app (Cmd-Q / Dock > Quit) to stop the server it started (and, for the widget, its window).

property projectDir : "__PROJECT_DIR__"
property pythonExe : "__PYTHON__"
property serverPID : ""
property appPort : "8501"
property widgetMode : "__WIDGET__"

on run
	set projectDir to my locateProject()
	if projectDir is "" then
		quit
		return
	end if
	if my serverUp() then
		-- already running (started earlier or by hand): just open it
		set serverPID to ""
	else
		set logFile to POSIX path of (path to library folder from user domain) & "Logs/SpeechEmotionRecognition.log"
		-- Only the python process is backgrounded, with stdin/stdout/stderr all redirected: otherwise
		-- `do shell script` waits for the pipe to close and the launcher hangs.
		set cmd to "cd " & quoted form of projectDir & " || exit 1; nohup " & quoted form of pythonExe & ¬
			" -m streamlit run app/streamlit_app.py --server.port " & appPort & ¬
			" --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false > " & ¬
			quoted form of logFile & " 2>&1 < /dev/null & echo $!"
		set serverPID to do shell script cmd
		display notification "Loading the models, this takes a few seconds..." with title "Speech Emotion Recognition"
		set ready to false
		repeat 180 times
			delay 1
			if my serverUp() then
				set ready to true
				exit repeat
			end if
		end repeat
		if not ready then
			display dialog "The SER server did not start. See the log:" & return & logFile buttons {"OK"} default button 1 with icon caution
			my stopServer()
			quit
			return
		end if
	end if
	my openPage()
end run

on reopen
	my openPage()
end reopen

on widgetProfile()
	return POSIX path of (path to application support folder from user domain) & "SpeechEmotionWidget"
end widgetProfile

on openPage()
	set base to "http://localhost:" & appPort
	if widgetMode is not "1" then
		open location base
		return
	end if
	set u to base & "/?view=widget&autostart=1"
	try
		-- A Chrome "app" window: no tabs or address bar, sized like a widget. Its own profile remembers the
		-- microphone permission and lets the widget start listening without an extra click.
		do shell script "test -d '/Applications/Google Chrome.app'"
		do shell script "open -na 'Google Chrome' --args --user-data-dir=" & quoted form of my widgetProfile() & ¬
			" --app=" & quoted form of u & " --window-size=660,150 --autoplay-policy=no-user-gesture-required" & ¬
			" --no-first-run --no-default-browser-check"
	on error
		open location u
	end try
end openPage

on idle
	return 3600
end idle

on quit
	if widgetMode is "1" then
		try
			do shell script "pkill -f -- " & quoted form of ("--user-data-dir=" & my widgetProfile()) & " || true"
		end try
	end if
	my stopServer()
	continue quit
end quit

on serverUp()
	try
		set r to do shell script "curl -s --max-time 2 http://localhost:" & appPort & "/_stcore/health"
		return r contains "ok"
	on error
		return false
	end try
end serverUp

on stopServer()
	if serverPID is not "" then
		try
			do shell script "kill " & serverPID & " 2>/dev/null || true"
		end try
		set serverPID to ""
	end if
end stopServer

on locateProject()
	set d to projectDir
	repeat
		try
			do shell script "test -f " & quoted form of (d & "/ser/__main__.py")
			return d
		end try
		try
			set chosen to choose folder with prompt "Locate the 'Speech Emotion Recognition' project folder (the one containing README.md and the 'ser' folder):"
		on error
			return ""
		end try
		set d to POSIX path of chosen
		if d ends with "/" then set d to text 1 thru -2 of d
	end repeat
end locateProject
