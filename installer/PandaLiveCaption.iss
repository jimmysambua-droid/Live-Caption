#define AppName "Panda Live Caption"
#define AppVersion "1.0.0"
#define AppPublisher "Panda Live Caption"

#ifndef ProductDir
  #define ProductDir "..\dist\PandaLiveCaption"
#endif

[Setup]
AppId={{A32F8F15-587F-4A53-95CA-6DEBDCC8ED52}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\PandaLiveCaption
DefaultGroupName=Panda Live Caption
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\PandaLiveCaption.exe
OutputDir=..\dist
OutputBaseFilename=PandaLiveCaptionSetup
SetupIconFile=..\assets\panda.ico
VersionInfoVersion=1.0.0.0
VersionInfoCompany={#AppPublisher}
VersionInfoDescription=Panda Live Caption installer
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
DisableWelcomePage=no
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#ProductDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Panda Live Caption"; Filename: "{app}\PandaLiveCaption.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Panda Live Caption"; Filename: "{app}\PandaLiveCaption.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\PandaLiveCaption.exe"; Description: "Launch Panda Live Caption"; Flags: postinstall nowait skipifsilent
