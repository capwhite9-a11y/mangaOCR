[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OrtRoot,
    [string]$Python = 'python',
    [string]$BuildAndroid
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $OrtRoot).Path
$ops = Join-Path $PSScriptRoot 'comic_ocr_ops.config'
$out = Join-Path $root 'build/b2-arm64'
$flags = @('--minimal_build', 'extended', '--disable_exceptions', '--disable_rtti', '--skip_tests')
foreach ($path in @($env:ANDROID_HOME, $env:ANDROID_NDK_HOME, $env:JAVA_HOME)) {
    if (!$path -or !(Test-Path -LiteralPath $path -PathType Container)) {
        throw 'Set ANDROID_HOME, ANDROID_NDK_HOME and JAVA_HOME to valid directories.'
    }
}
[void][IO.Directory]::CreateDirectory($out)
if ($BuildAndroid) {
    # For trees with a build_android.py wrapper that produces an AAR under --build_dir.
    & $Python $BuildAndroid --android_abi arm64-v8a @flags --include_ops_by_config $ops --build_dir $out
    $publish = $out
} else {
    # Upstream v1.20.1 passes the ABI and native build flags through JSON to build.py.
    $builder = Join-Path $root 'tools/ci_build/github/android/build_aar_package.py'
    $settings = Join-Path $out 'b2-settings.json'
    @{
        build_abis = @('arm64-v8a')
        android_min_sdk_version = 26
        android_target_sdk_version = 35
        build_params = $flags + @('--android', '--build_java', '--build_shared_lib',
            '--cmake_generator=Ninja', '--parallel=2', '--use_nnapi')
    } | ConvertTo-Json | Set-Content -LiteralPath $settings -Encoding Ascii
    & $Python $builder --build_dir $out --config Release --include_ops_by_config $ops $settings
    $publish = Join-Path $out 'aar_out/Release'
}
if ($LASTEXITCODE -ne 0) { throw "ORT build failed ($LASTEXITCODE)" }
$archives = @(Get-ChildItem -LiteralPath $publish -Recurse -File -Filter '*.aar')
if ($archives.Count -ne 1) { throw "Expected exactly one AAR in $publish" }
$libs = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot '../../app/libs'))
$destination = Join-Path $libs.FullName 'ort-comic-arm64.aar'
Copy-Item -LiteralPath $archives[0].FullName -Destination $destination -Force
Get-FileHash -LiteralPath $destination -Algorithm SHA256
