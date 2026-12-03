on run argv
  set outputDirectory to item 1 of argv
  set outputName to item 2 of argv
  with timeout of 10 seconds
    tell application "System Events" to tell process "Neural Flow Studio"
      set frontmost to true
      set originalName to value of text field "保存为：" of splitter group 1 of sheet 1 of window 1
      set buttonNames to name of every button of splitter group 1 of sheet 1 of window 1
      keystroke "g" using {command down, shift down}
      repeat 30 times
        if exists text field 1 of sheet 1 of sheet 1 of window 1 then exit repeat
        delay 0.1
      end repeat
      set value of text field 1 of sheet 1 of sheet 1 of window 1 to outputDirectory
      key code 36
      repeat 30 times
        if not (exists sheet 1 of sheet 1 of window 1) then exit repeat
        delay 0.1
      end repeat
      set value of text field "保存为：" of splitter group 1 of sheet 1 of window 1 to outputName
      click button "保存" of splitter group 1 of sheet 1 of window 1
      return {originalName, buttonNames, outputDirectory, outputName, "native 保存 clicked"}
    end tell
  end timeout
end run
