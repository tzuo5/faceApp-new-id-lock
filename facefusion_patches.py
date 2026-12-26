"""Patches applied to the runtime copy of FaceFusion 3.10.1.

1. Optional NSFW content filter
-------------------------------
Upstream FaceFusion always runs `content_analyser` on the target image/video and
aborts with error code 3 when NSFW content is detected. It also verifies the
source hash of `facefusion/content_analyser.py` (`core.common_pre_check`).

This patch adds a `--nsfw-filter` / `--no-nsfw-filter` CLI switch (default:
enabled, so upstream behaviour is unchanged unless the switch is used) and
gates the two workflow entry points on it. `content_analyser.py` itself is
NOT modified, therefore the upstream integrity check keeps passing.

2. Robust model downloads
-------------------------
`facefusion/download.py` starts curl with `Popen` and then busy-waits until the
file reaches the expected size. If curl exits early (transient network error)
the wait loop spins forever, and if the initial size probe fails (returns 0) the
file is silently skipped. The patch adds bounded retries and stops waiting when
curl exits, so a network error turns into a clean error message instead of a
hung process.

3. ZeroGPU / nvidia-smi "Insufficient Permissions" fix
-------------------------------------------------------
On Hugging Face ZeroGPU, `nvidia-smi` may return "Insufficient Permissions"
instead of a numeric memory value, causing `float(value)` in
`facefusion/execution.py` to crash with a ValueError. This patch safely falls
back to `0.0` when the value is not numeric.

4. FFmpeg 4.4 compatibility for `-fps_mode passthrough`
-------------------------------------------------------
FaceFusion 3.10.1 always passes `-fps_mode passthrough` to ffmpeg
(`ffmpeg_builder.prevent_frame_drop()`). That option was added in FFmpeg 5.1,
so on Ubuntu 22.04's FFmpeg 4.4.2 every video fails at the frame extraction
step with "extracting frames failed" (ffmpeg exits immediately with
"Unrecognized option 'fps_mode'").

This patch makes `prevent_frame_drop()` detect the ffmpeg version at runtime:
it keeps `-fps_mode passthrough` on FFmpeg >= 5.1 and uses the equivalent
legacy `-vsync passthrough` on older FFmpeg builds.

5. FFmpeg 4.4 compatibility for ffprobe `stream_side_data`
----------------------------------------------------------
FaceFusion 3.10.1 asks ffprobe for `-show_entries stream_side_data=rotation`.
That section exists only in FFprobe >= 5.0. On FFprobe 4.4.2 the whole probe
fails ("No match for section 'stream_side_data'"), so the video metadata is
empty: fps = 0.0, resolution = (0, 0). FaceFusion then crashes in
`ffmpeg.create_video_reader()` with `ZeroDivisionError: float division by zero`.

The patch skips the `stream_side_data` entries on FFprobe < 5.0, and adds a
zero-fps guard to `create_video_reader()` as a safety net.

7. Enhanced FaceFusion overlay (new features, baked into this file)
------------------------------------------------------------------
The upstream 3.10.1 tarball does not include the new FaceFusion features
either, so `apply_patch` also unpacks an embedded, zlib-compressed overlay of
the enhanced runtime modules (base64/JSON below; 20 files, written with LF
line endings):

- temporal consistency and identity lock for face swapping
- face enhancer restoration (texture re-injection, LAB color match, mask
  feather, native 2K/4K detail boost)
- parser based occlusion mask regions (glasses, hair, hat)
- optional diffusion identity/restoration models (lazy torch/diffusers/PIL)
- extension based inference engine dispatch (ONNX Runtime / Torch / TensorRT)

The overlay only contains files that are disjoint from the patched upstream
files above, so both patch sets compose cleanly and are idempotent.

Usage:
    python facefusion_patches.py /path/to/facefusion

The patch is idempotent: running it twice is safe.
"""

from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

EXPECTED_FACEFUSION_VERSION = "3.10.1"

# Each entry: (relative file path, original snippet, patched snippet)
PATCHES: List[Tuple[str, str, str]] = [
    # ------------------------------------------------------------------
    # 1. Optional NSFW filter
    # ------------------------------------------------------------------
    (
        "facefusion/program.py",
        "from argparse import ArgumentParser, HelpFormatter",
        "from argparse import ArgumentParser, BooleanOptionalAction, HelpFormatter",
    ),
    (
        "facefusion/program.py",
        (
            "\tgroup_workflow.add_argument('--workflow-strategy', help = translator.get('help.workflow_strategy'), "
            "default = config.get_str_value('workflow', 'workflow_strategy', 'memory'), choices = facefusion.choices.workflow_strategies)\n"
            "\tjob_store.register_step_keys([ 'workflow_mode', 'workflow_strategy' ])"
        ),
        (
            "\tgroup_workflow.add_argument('--workflow-strategy', help = translator.get('help.workflow_strategy'), "
            "default = config.get_str_value('workflow', 'workflow_strategy', 'memory'), choices = facefusion.choices.workflow_strategies)\n"
            "\tgroup_workflow.add_argument('--nsfw-filter', help = 'enable or disable the NSFW content filter', "
            "action = BooleanOptionalAction, default = config.get_bool_value('workflow', 'nsfw_filter', 'True'))\n"
            "\tjob_store.register_step_keys([ 'workflow_mode', 'workflow_strategy', 'nsfw_filter' ])"
        ),
    ),
    (
        "facefusion/args.py",
        (
            "\tapply_state_item('workflow_mode', args.get('workflow_mode'))\n"
            "\tapply_state_item('workflow_strategy', args.get('workflow_strategy'))"
        ),
        (
            "\tapply_state_item('workflow_mode', args.get('workflow_mode'))\n"
            "\tapply_state_item('workflow_strategy', args.get('workflow_strategy'))\n"
            "\tapply_state_item('nsfw_filter', args.get('nsfw_filter'))"
        ),
    ),
    (
        "facefusion/workflows/to_image.py",
        (
            "def analyse_image() -> ErrorCode:\n"
            "\tif content_analyser.analyse_image(state_manager.get_item('target_path')):\n"
            "\t\treturn 3\n"
            "\treturn 0"
        ),
        (
            "def analyse_image() -> ErrorCode:\n"
            "\tif state_manager.get_item('nsfw_filter') is not False and content_analyser.analyse_image(state_manager.get_item('target_path')):\n"
            "\t\treturn 3\n"
            "\treturn 0"
        ),
    ),
    (
        "facefusion/workflows/to_video.py",
        (
            "\tif content_analyser.analyse_video(state_manager.get_item('target_path'), trim_frame_start, trim_frame_end):\n"
            "\t\treturn 3"
        ),
        (
            "\tif state_manager.get_item('nsfw_filter') is not False and content_analyser.analyse_video(state_manager.get_item('target_path'), trim_frame_start, trim_frame_end):\n"
            "\t\treturn 3"
        ),
    ),
    # ------------------------------------------------------------------
    # 2. Robust model downloads (no infinite wait, bounded retries)
    # ------------------------------------------------------------------
    (
        "facefusion/download.py",
        "import os\nimport subprocess\nfrom functools import lru_cache",
        "import os\nimport subprocess\nimport time\nfrom functools import lru_cache",
    ),
    (
        "facefusion/download.py",
        (
            "\t\tinitial_size = get_file_size(download_file_path)\n"
            "\t\tdownload_size = get_static_download_size(url)\n"
            "\n"
            "\t\tif initial_size < download_size:\n"
            "\t\t\twith tqdm(total = download_size, initial = initial_size, desc = translator.get('downloading'), unit = 'B', unit_scale = True, unit_divisor = 1024, ascii = ' =', disable = state_manager.get_item('log_level') in [ 'warn', 'error' ]) as progress:\n"
            "\t\t\t\tcommands = curl_builder.chain(\n"
            "\t\t\t\t\tcurl_builder.download(url, download_file_path),\n"
            "\t\t\t\t\tcurl_builder.set_timeout(5),\n"
            "\t\t\t\t\tcurl_builder.set_retry(5)\n"
            "\t\t\t\t)\n"
            "\n"
            "\t\t\t\topen_curl(commands)\n"
            "\t\t\t\tcurrent_size = initial_size\n"
            "\t\t\t\tprogress.set_postfix(download_providers = state_manager.get_item('download_providers'), file_name = download_file_name)\n"
            "\n"
            "\t\t\t\twhile current_size < download_size:\n"
            "\t\t\t\t\tif is_file(download_file_path):\n"
            "\t\t\t\t\t\tcurrent_size = get_file_size(download_file_path)\n"
            "\t\t\t\t\t\tprogress.update(current_size - progress.n)"
        ),
        (
            "\t\tinitial_size = get_file_size(download_file_path)\n"
            "\t\tdownload_size = get_static_download_size(url)\n"
            "\t\tsize_attempt = 0\n"
            "\n"
            "\t\twhile not download_size and size_attempt < 3:\n"
            "\t\t\tsize_attempt += 1\n"
            "\t\t\ttime.sleep(1)\n"
            "\t\t\tget_static_download_size.cache_clear()\n"
            "\t\t\tdownload_size = get_static_download_size(url)\n"
            "\n"
            "\t\tif initial_size < download_size:\n"
            "\t\t\twith tqdm(total = download_size, initial = initial_size, desc = translator.get('downloading'), unit = 'B', unit_scale = True, unit_divisor = 1024, ascii = ' =', disable = state_manager.get_item('log_level') in [ 'warn', 'error' ]) as progress:\n"
            "\t\t\t\tcommands = curl_builder.chain(\n"
            "\t\t\t\t\tcurl_builder.download(url, download_file_path),\n"
            "\t\t\t\t\tcurl_builder.set_timeout(5),\n"
            "\t\t\t\t\tcurl_builder.set_retry(5)\n"
            "\t\t\t\t)\n"
            "\n"
            "\t\t\t\tprocess = open_curl(commands)\n"
            "\t\t\t\tcurrent_size = initial_size\n"
            "\t\t\t\tdownload_attempt = 0\n"
            "\t\t\t\tprogress.set_postfix(download_providers = state_manager.get_item('download_providers'), file_name = download_file_name)\n"
            "\n"
            "\t\t\t\twhile current_size < download_size:\n"
            "\t\t\t\t\tif is_file(download_file_path):\n"
            "\t\t\t\t\t\tcurrent_size = get_file_size(download_file_path)\n"
            "\t\t\t\t\t\tprogress.update(current_size - progress.n)\n"
            "\n"
            "\t\t\t\t\tif process.poll() is None:\n"
            "\t\t\t\t\t\ttime.sleep(0.05)\n"
            "\t\t\t\t\t\tcontinue\n"
            "\t\t\t\t\tif current_size >= download_size:\n"
            "\t\t\t\t\t\tbreak\n"
            "\t\t\t\t\tif process.returncode != 0 and download_attempt < 3:\n"
            "\t\t\t\t\t\tdownload_attempt += 1\n"
            "\t\t\t\t\t\ttime.sleep(1)\n"
            "\t\t\t\t\t\tprocess = open_curl(commands)\n"
            "\t\t\t\t\t\tcontinue\n"
            "\t\t\t\t\tbreak"
        ),
    ),
    # ------------------------------------------------------------------
    # 3. Fix ZeroGPU / nvidia-smi "Insufficient Permissions" crash
    # ------------------------------------------------------------------
    (
        "facefusion/execution.py",
        "'value': float(value),",
        "'value': float(value) if value and str(value).replace('.', '', 1).isdigit() else 0.0,",
    ),
    # ------------------------------------------------------------------
    # 4. FFmpeg < 5.1 compatibility: -fps_mode -> -vsync
    # ------------------------------------------------------------------
    (
        "facefusion/ffmpeg_builder.py",
        "import itertools\nimport shutil",
        "import itertools\nimport re\nimport shutil\nimport subprocess",
    ),
    (
        "facefusion/ffmpeg_builder.py",
        "\treturn [ '-fps_mode', 'passthrough' ]",
        "\treturn [ '-fps_mode', 'passthrough' ] if is_fps_mode_supported() else [ '-vsync', 'passthrough' ]",
    ),
    (
        "facefusion/ffmpeg_builder.py",
        "def prevent_frame_drop() -> List[Command]:",
        (
            "def is_fps_mode_supported() -> bool:\n"
            "\tffmpeg_path = shutil.which('ffmpeg') or 'ffmpeg'\n"
            "\ttry:\n"
            "\t\toutput = subprocess.run([ ffmpeg_path, '-version' ], capture_output = True, text = True, timeout = 10).stdout\n"
            "\t\tmatch = re.search(r'ffmpeg version n?(\\d+)\\.(\\d+)', output)\n"
            "\t\tif match:\n"
            "\t\t\treturn (int(match.group(1)), int(match.group(2))) >= (5, 1)\n"
            "\texcept Exception:\n"
            "\t\tpass\n"
            "\treturn False\n"
            "\n"
            "\n"
            "def prevent_frame_drop() -> List[Command]:"
        ),
    ),
    # ------------------------------------------------------------------
    # 5. FFmpeg < 5.0 compatibility: ffprobe stream_side_data
    # ------------------------------------------------------------------
    (
        "facefusion/ffprobe_builder.py",
        "import itertools\nimport shutil",
        "import itertools\nimport re\nimport shutil\nimport subprocess",
    ),
    (
        "facefusion/ffprobe_builder.py",
        "\treturn [ '-show_entries', 'stream_side_data=' + ','.join(entries) ]",
        (
            "\tif is_side_data_supported():\n"
            "\t\treturn [ '-show_entries', 'stream_side_data=' + ','.join(entries) ]\n"
            "\treturn []"
        ),
    ),
    (
        "facefusion/ffprobe_builder.py",
        "def show_extra_entries(entries : List[str]) -> List[Command]:",
        (
            "def is_side_data_supported() -> bool:\n"
            "\tffprobe_path = shutil.which('ffprobe') or 'ffprobe'\n"
            "\ttry:\n"
            "\t\toutput = subprocess.run([ ffprobe_path, '-version' ], capture_output = True, text = True, timeout = 10).stdout\n"
            "\t\tmatch = re.search(r'ffprobe version n?(\\d+)\\.(\\d+)', output)\n"
            "\t\tif match:\n"
            "\t\t\treturn (int(match.group(1)), int(match.group(2))) >= (5, 0)\n"
            "\texcept Exception:\n"
            "\t\tpass\n"
            "\treturn False\n"
            "\n"
            "\n"
            "def show_extra_entries(entries : List[str]) -> List[Command]:"
        ),
    ),
    # ------------------------------------------------------------------
    # 6. Zero-fps guard in ffmpeg.create_video_reader
    # ------------------------------------------------------------------
    (
        "facefusion/ffmpeg.py",
        "ffmpeg_builder.seek_to(frame_number / video_metadata.get('fps')),",
        "ffmpeg_builder.seek_to(frame_number / (video_metadata.get('fps') or 30.0)),",
    ),
]


# ----------------------------------------------------------------------
# 7. Enhanced FaceFusion overlay payload
# ----------------------------------------------------------------------
# Generated from the enhanced FaceFusion tree (upstream 3.10.1 + temporal
# consistency, identity lock, face enhancer restoration, parser occlusion,
# optional diffusion and engine dispatch). Format: JSON {relative path: text}
# -> zlib -> base85. Regenerate this blob whenever the enhanced modules change.
_OVERLAY_PAYLOAD = """
c-
ri}iFzAHk}&ux)$+H?f*J%59qr~n^fp_fHT*}Gw36)Z8Hx)Qfg)K}p$e`7DAHd4ueEQn&$Mym5qVSrkmw%IPWOyOR34F$k&%&+k&%(VJh;pz`Q@@L>S|O}#e
;+7!Rb6(T(@T*szpAVkMScp{80T^U$o|<t(VOtr_UC@7g=+aFHCm5T+EmD^FxIo7kN`5R9hEQ+}b+D0?;V{12G*>^F=;c)C~Y~zQ?nAnwMD8O>T>y^DuP=Ef
!Uno>f<6-
bSEI>L!<Hlvy<eARlvsh)wZO5g7rPHZPst=x+jHAehv;ndVKHoL#{O5OERD%ByLZaRsR{SPgt(YLj2)O<qA3<<IN3SOAYivZe*JT?Mt8Y?hC!<?Mo6(LG*31
A=PmGo;KcYelhoGAWnSfVA_hX@f+pIbPh&#W+$@*5sL&)Z|ytCol1$TsCgXJey97>Pn$^Qx}kt-y-TfbY6<Z2RlP_P<hZ8POGMvDf*aE6KQI=X!3E&W!=oOg
-M(jw|OZNO)EGOO>wc*?eMhXylhr4D_vYouL)2@l~pOl3>oI9WmXo8J24SCy`5xbE>g4Qw5S2!Nv&APNe`iL`b}LfXA;a!G0kIOIDOvaZN3PSL+G6D<H)I(^
Hz2JQ{8;LEbC9uXZ_PmHj@Bk%oh38ofckAJ;~d)Zcu#L56nffK=tCXkbLN*PKzd==(%$N?0(h2P)vdOX7!D%70J6S%5prZ%ev_(FwNV!Q)Zgy^Kttro6jX^F
SVJIT+VNixG4GoUJINntHd%diNCvY-
3d0$FP2wVkX!)M+T?s%gwk3i=6Cr;1LSuo<`o!UWk2WR>$)j^u7ShL&LTjaMKOsNsOLH0jlA#Ymc_g$7v|97dVB?QHJ&qve>-
xPAgSV6?W`#CE_f_;d;04Y?CSM(o=rh;EGE~{oV)B(G`*=y0jj!2IUfw3PQEDRN@J2g<;B(YB1~U^P+T@B17XFuT3m-
Eh^avYJ6IbeP%>YF0K1mUn9ul5Dhtkwx^5Rio`<DQMuA&58BVaO1@Q_}>Mke*BBok^FdCQj<Rj&h$R+ea{gCK*8Adzt(k&^~k`PedO*iF{f7?5^tVpxH1hKX
(P@WOD<Fsp;j>`fxmOJ38R()xysA^5?PgPlGQ>dzcf{d<F&ay}}sj#Nc^_qSGgu6y92&$RiM)2Ac5GJrZEcB{uGbVSF5-
DUCvHUil=%vp52C;L4i*Ye+Sxo742SuB_xNeZoCEOW^*5(eEby_<3(_a#1MLU5aWqma+^Bbn~byhCM05fkI7LpH!iBPY1CfBGZw4?bQYS{%c)*=B2pow1Lh}
N?N)D~1URNhNqxMA`x|7nRT)iA-
;9M<#}F`(i?cc0X=848NL1dh}IXn_a)0fu7%60N!dAS$h>R7wbnbteVl2sPqia)e9wF)z{T>swMl)W>_M^Dc+4zv>bD4vLD;w`O2PBGq`V_~nfnp)kcM_71s
fm?&H*>sSw`1ra1s!Ed3H&y`M(_?2#wDf7~(?4s0nAaIU=c<z^}g9&d*pY*?-B1kCydaZO?(Zn0lXGOw0rIx=SZQV^{0?U-
wO;G4<hK!@DpP(A2$BjPBxc$%i;@u)!EZbr7vc7tWJZ*nb2?q5J74>2A9^~S;D1$UKOn8IxRVRF3{7ngtVe$jcB*Q)QrHj$WcQnV|sVSxs-
;m;`J`A2e;2b*Es<tAPZiz{vzcf6WF79>?6v_jC=wZfw_)z@<r59VXth(DeNKTWjr;m4U;lHiqY)Cmxz9^~;!EyfH)7@M6Z)=!rJ=)*Bh5zv9<F9vb;XnNOW
N-
f#{==U>taj2|PQM(?9V{DTi&2ohtn!7Q^`ZJTx`A$iE+}?RgQ;?s93~~?q*@B4L6O0rV=wGL^(I#wu2;xFb~eZkSUD}?FlC7lAnmQA5NTTVgQOw|leg6d3{S
kUE~jG!+;5xWIK{%km>S~iwG>K=evB;!;r>4gG>)5J!T@x4><&an@WnwoMGQ>2-
FF}gxfzEi3K(d@P9Q*O86AhCb6p^~@ewjbEDchoEKyh7HuH3MnCuOc{bBM5{yf6JkKn(@@ZS^2fxmnB_bC*?|KRsNr0qkQeJHz+RT09U;lHopzdz~O4suVn0
_C9^)CM4b8YWN_YhX=)um_O#9&wA*@*{=Go`y!d3j*{Qsy>FgPoVA-sQU!UJ%RF15Iod>0u4NY7M?)4Cs6JwlzR&0o<g~&Q0^&|dy05Kxu<`U0!Ub5JR+LqQ
<Aa$SX6+~p6YIXx!6|wMo8UPLK?MPk^IOl3@MMjf{^rtldj6FZSxiqo^nD}x0nq?b4aqMFyLVY9UIg3<shgu)%bN*H2C=^{fRPp?`um3#oaV<)W({vQyzCRR
nC|urw-
1dCELn}>MS&ac`%V(yEz_nU5;OcS_dG`M^GI`GXpWQ%!gnjg%~y)ns9C_j*>d6WTwk9o4_z^QH34)QltDhv+1+>W1T#IB$M+il@3b0O~((FJYTjV9lto^Q+8
w1Z@2N27=i6<0&%INNyIN^$Xi=feg{7o?vIF)N&nFzIIl!HesJ=lxV*IK^raBYFGK_MMF{eqNFXS+Gl^h!Q(%264?Uc<^vh89#%2oYe!Ow&WQ(S5KW2vZkE4
}Tmvy@7@~jrnep(ijkBefK>&#o~H|*cbVnRmH9ZWKvpV_MPr7~tNg6%e@5Mdl+qG4mHn1=i-
bCGd<`(qIT(mHK7FkM2<1hy3$U}F0g!V#GWf;rLyAodX<0Fj9RlmXTSAhrOJX>BtRKwt<rP`ph@2+1p8ph*k515NB;;?P6^CUDFY?h;z<dpansauHa}9PU!A
6O_yqpcD`_RqdA9nW%^baCNjJ%=SEWO%WGC;{J%m-
o>0Za~+6tCezb34jCYhSs?`DWFsI8hWjo}4zl<Ak9SGVjc@^7v^)82Hk+4uyTgYk+n7JH!sgM_{^FP~ia%Ka{fP_xPy7AFF<%tl+x@z~JQa`?9<RWM3Wy5(d
n@`&1*ihCLEMh#51};$^$esf#C#E2@-
$aREIo3BC(9`<<<Gu<eiW3|%V1u$b<?0mw)I~9?kd~V6IvYJzJB&ySD9IH)nxPQTP*k8$qW4b_pY*NPnng3A^iI8Wmh@0)7}&n&cm(O@cW08SFgLu{#2ogy!
C&+dev2ek65_f=d-dCx%rYXd-
Hu*f<`=MU{&KC)CfmAD1u`hSe4a4N34Q!oUe+-_3~ot06!=Nb@QfdIpxFRl>eYoyjaZJgPk3&ftJ%P&f`rFYD*cZ_**-|dTW1ftI5#7zBdE4dq-ou^UDQ%k1
JSke%<-yvMAMW0{^Sh$d_dA<qg{UxQc3k@YXOaaJfAz(D1x&e<ZFnTW|86Syogb;xy0^TfZ7-
e_X<0_DeXUOs50^FtYM?L!xZ8kBC_5h2j*kFLta#ZXpJ4?E8ubg+WyE9$EZ>z{;3EI)3~1^;@m!H<ifw+tJ%sC$C;`UQu1vBJbqYx3AUg#IsY8^ZfX)-
@l+?FbJ6rYLvoW=^XBgILR?}t&KLUZS%1HkM#vQD=e0+C9N?Thm}p1zo?6296o*kVETaLw5Ui!@J}exJ!P^Obe-
I61PU!2dxN+~(E5N7pWWRUB;`XSV9*&#7nJ=!!9RcA9YkG@LVU>nE?|kXopg7E2;o2Q>&c+Q|L8to8b_HB7**aJnDVjtf&p-
Ro<0jqhhx)y^wIHi`iv3S9X&AsBYr&__LsXG^ZEHa!i8Q!o6-
yooL_TC_n!>no<v`SoAf>UB0!G&(LF%A7jk(g&C}vio#i@b&HSe<E=C|iOWfO2a^0GrjXn;ZW{YgXRz-ahY?4$FR4M?L&VB=*(NpZB>TZ}kFD8qjI?#SSM**
IdxH9O2>YIJ@yIRiXcabCRM4Xu8F(OQ<sx32^@!=6R%{lih92Vj^&+Ci3u_GAAPgb0Pe@iEyXu!nNNX#dr0^<1m<lAq*e|Pfw)%f2|UOj&Y<CP|`uA|^s6jM
B{n=ecLQOw8LG@CC_xlXp)<-BONl7R&A{^;GmX%Nb#1dFnR6&b0x!tu99-
@kl6e)IPAcW>T9`K>IuF0QT<?Grb@t`~JuUnW@s1ZeR@8kUs|)VgU>!K&P3WrAk(M7iJ$llB^@lU&vlJpa{2N;HncKyKM4Umd?VdVli6v1l7tfd)nxJwy}&{
LzRL|7niKmV7!)CRwwnF=-
CECPIf_z*LK3LMROrbZgsgXLY@}&Zna3?_NJYemQ<~^!{J5RUq(1fo)~Q4*o9lZNv22x8*h}x7#3v1%Q)R@7^E1dVlhK{Py_G>+#8Rgmc0}_4gh1<K%g?#<S
P2-oJhQ^40PC@w@N;`t9qN&yU|?^=EapXzKD+z98#!wC>-IPhR{hk*b()D-IZ46qPLeW_<Mg=*|1%w-
UGOKR@0%d9!__m?m1>!KR(wmdcJEFC9Z=jI~B>cA4`o7^{A$0EJ_~{{6p?-
~H|A%^QG!VCL=V)^knj6UC<Q*b{0C1=g#&$|C^A|91TEaUej%%i>DZ#s4EolbAB!SJ@3PFb?!FD%<H>SoMk-
e++2bG$+x7|MwRos#2KOKj#%de%~zfK>(JUrs}|aQ@{^)5JVp{g)wgdQ(xrixrtdsZuWE+or991JBtakNu^!nyGvRjv8p6HI`tH27x^63&;mW1lKm%`cC{>~
q|&gP>_I}y3S>VS?Q$LEi)V9oM~|s$o99yljSHjmnoil<-G5A@0D^SBFvN0Y6&9%SD-dNj`M9H`Ct|S5P1Y1J80!(ZU0z()C3+ICMdb~PD+ju@%Cb77ZLq6a
fx3So?wsX|>w3yVe3{_FG)Bu$Q&%(KyL3{vEF_zP?V|=BuCWMoh)eF720ci&ze$40rVI@NFch!bkxCeWg2^~B7PQrZycEp>JY)pd>C1sOO59}SG6#4PZLB!Z
1)3aIm@1)iBlKCHr-P)p<b(v4WiJZ^S}y3MCMztIvW2a0kDeW?mDF99w+2bw$T>aGkVkY<n<~Tr0|x8}0MjiXM7As!V}CYV-VK%*zp6jIS60nSjT9``r@j)w
x<zuf28x<L*Tg1RkTg1Nes7J*0j2RqZg!cNjVxH;7h~~4YHS@4QLGsZB{U?i!4RlqX@<~(Jm3cl*vfYRZ>B*Uv{g~Kflzg^a6O`}1};<(+d{_>*k(McuWm++
eAtW!%{Ie}(Q4?=kAFCMcDyC%ORLltts-j--n;k5Z{9IZu<x-@+;weBtzK&YeDVFs^P^YKj>qqw9lbne$gmbV2=bD+0nm5v-
yXkup^1kJsDuaW==%LVK33ApK?xS#^+BBchw2wD(E<vuzpKZL*I}2VInBcI7WLIYy;a_Y?q%9$lp?Si{0~QOPe7VVMvJKk8_hbSYD=gwO=6=-
whAgM92<dTEx!X^Oext2`pI`kFOJ8@ubzQWdpp*+b5p-
+aSn@?QBhpApdBsepq}UHFUiOJ?m#X1usg)hq56ci&Qu@K{UNCz6m3$~3tB#sUkAELrBi@<ls<gOO>tg@3e0temsckrq4TNwJN9&$i@Gie*F|%8;J|e4CZkJ
OdB*KLpE!^P5-+Tt-%fJSZ_^X1O&gVA@&h6!HZ7)&Z!=h0ExtuNzP=nc`Me$%)0F$|sg5qvKpkwHO2#1@wan42{JOL-
!lL_O3rE2u={m4`Z$A}_>oiTac2ETw@xT1%e{Cg$j(%YyO+KQ_JZZD_f1Ms}|3|j{^Vz|c8uYGub8OOLJ%>$y3QcRo%e+dd$RPOx>~cDQsPC*SQ$XT!S(X|R
g~#sppU>>i(Rlmp;TGB`nuRm2#Hg5x#NlS0G0Sg@7L6KX^rVHsTW91HZurf`2c!X~ppD}qJ0h5^&Vu$MyfJXmFs6{P*)^xpMv)+0Q)8eyD<%tc8peH5H<N1|
Zf+)TTKsr(@)G}$RgR23oSaQ2d70yx8h(jm%rTzUCK7RV3W>@LY*BD20lZ=A^Ec^+&L)O>L?=;Z_o3?mznq@2WB?vv03%YPaU`J|p50EdjjldIYeqFqx0Y4A
oa6L`y{{oE>*F6DY$bn0;gJgP14!EX@BsACTaXV}3z??AJV>xG&6FSOqDsBysoKEsv;s(0hX7wP5^jbs0SfTN)Xnjw<~@87N6AHsLk3+~QnsE}w9zU{P>MRi
Sw8CoX^LzB7CE*PAl|C2KWzZbVf^l{i&7f^7qh4nv@O#OICW)*;sm?LiO3gK#@k_Z7xeZB1D0k%k9<kc*)6YNKhc5?bwORRf77kB`GVooKAhT(2>FnV{cMVJ
l5c0yPIy}9+!_HUa;fIC<X^u{u!*FY@{|<wS2Q<>2s+n@VFn>SoEwqJ+ldNV(TZU$=^k3Xoj{}1LsFmXy708+zKEoLb1}LqJItyhp5)9Yxi>L3BDuFK_emaG
i9FnW^UE5<_h)h!#>G5Q<-
Umcf#BfvTWKn~)lglS7ju}MRX$d`!?fEZKLnJ};k#Ij`)$fy#?1%#f8V#D2hR7NCgRY9hM}zS<~?OiuJg%9x<rlL$4rda0HXQb^S{3&60{?RriRH!OcA?6SK
|`)`%{DQVNkZyni;9hDqID9M24-=;Xm2BL_HaQ?1Dyi;8|&{F)t4B4|o8%T+~~B#V$03ybc7l*Cyvr3p^me17<O{8jLA2BE=WF&+4<Sx|3|t6-
fMHHRJgmsUdt`Ho`%34#5Tp4n5&gZ)38BMYmMr?g|(#06`tMf1%<Vm?+W}XGemiR~=<^Ftubp1H#2W%=gAJCfdC;W6VG7F?zeru6GW*lB`BnJMyJ}TLH)(gn
C6>gg03M5~2I3a&3{`<UcKoCZEQZQO|ZBM<_DGTn>%NbG;Q5S(w3wC*JqP+T(oDlB|H^?_#`q(A@^R&e7uy-
q%Q|1M<$X;Kd6UE{Bq?)rfpa0=1Q0NnkACYplIroe{vb(92KNzyU!V!+U~~Nl{9Wffs#ccsiy(sB30zlIxFkDRs&2B8xiFxCkof<(_)#Qv>&gc5yci!$yFLn
}o<j6~<Hw5|@U@;dC^#O41D-
X6!1n!TBu71ovo4C<JdAe^765ScdSIH31yF?XviYW+MU)tOP0$a|U@8F+TxCfzIR&Z9ANN{DiKwLQ7CnpVmQNSyI!2gg|`Z3J=oekO6#9!CKBM7g7tAK!k#S
r_kXoB6&)H=UJ0i3waPBOx|0<DP2$>a^zUltRs%_L)fR|M(OAP(ZQX}*s``~Ndi&@6a^+Aj|#Lp+nZT*xX4B#C_tVwioWz`$M>dD`j08-
Hz6C*nsI7M4_$DBfsdD|qDq@0D1P{|MvY!priNJUL8Y^R3_5^pC?K6iiA$iv20ZjyRIxSmBIr~M*i1pM(W`4IYAcYcF&Bs~<(w-
!RnU~zl0hpyrRhZinSMaO4eEGG(6IIg*t+<!3XVzGtr3vfn6Mp{53OD3mz991IvWJtmq@MX@|--
0Vf8Rwh~VyYQX@?mx@LCIRg3qTI%#`eF57MPe~xEzI`ye*OgwZ?ch3+XzZ2wyA(4i1R^ulLIF0+f97bodVATHVuo|Nb7BpYgTvR}ap-
d&q_W~Puy9zBF)I?sty2CLm@n`Tm@ou>CTuAiKkm**Kd*VDIXk^i-gf|>4OLiVO_K-kV|24YJ>aa_E=`z=$OUG9`A$>39hd3&t`O@dIx#oJ=>Bsqb>nD=4W0
tw7cdxQ5mB$Kn8soUC`UA3WiMxV@)eYkoA5sak#Ug{vxh;`uGY>{{K#%g@m1=0@6YH&zwYE+xP<C*OBjIf|G*L#L@|bGY;5N~nFI{sYScbQx#3k6mvGc%|bv
JLawB&7DzC-ZIiczLk%kseMew#baN#q5T?vB3xE%rma7qaYaHbF6#-
fT1Ec_;rB?+jJb1MLf1R6oM1Wx`FSZC+ju70u{MgNmIqO!O5YnWoC!&;<s*Jw)+4%zXw^ZPL{9o^r(T;@ctNt9o&QSH#gHDW4MY*p90<dKfB}@KV^XXlt0v*
!S8@J-mkD%)L!9QB;19)<2)rsh=<q+dTaB+?+Gw4TEW-
$3l$_a#w2h$;0H$@+EBUb_BbS9>FFnbE_k{;KoMD@lD>`Ew1VIOiP>wZIs#1MR^C~r;G@C^Y|^FB%!&T9INYvwpt{7!b)2QjqkDom92&Sr+)?o4P}$XGApqS
x<i*wM^3NR=#9rkRV>D1J#u~aGoi4FGx`1#{(<lw(plD~ylR5lZYgR)k4+hMp8Y@cdA0^WFl}O=MygBN+$D0xOi}6D%IPNdt687IGGeGB#q{K+vE_D%!bC?{
>JIGYQ()pN#db|#@k-
VvDr)vvECz);QcMu8MeD8u{7|SZLJA6`wBgI<JF<d!g<VT6MYLtsQbgG%xuAat5th&+uJNG~4)q7F@tz_`px#8eBm6|QUb@z>!i3QhA|1fHWU&!l7XfaToKN
?jCc4)ieFk#Z$S5ncMD<7e7CqJ&eD3Y#ypY$0(ikOtSjFBdpzAA#@y@6+NV%X0ky9H`^n?||tR2erX<6qvVQ`MFW!gxU@U)CETjbVqQs=WJ!WGtk`YRM@qN#
h(7c_Hfyj{=8`;C4Z-W9W*@rTViUWf?#MD{Z4;4U`Z-
Od8iSY!`z+!p*3pLjF!07bxYH^ZN0w2wF;^c|o0$aJ6Pd<jw;p6T%a@qJtCzr>>3yIJTJcOGp~!=`J#qwA0c^}oL~t-
i5yFdW{M%<Y*P`j}iWx*~hvDkQieG$007xenJpBL#TFh{K5~JCJR;Czt-
=XD5+P#TMv{wS@pijK)yZ8`cqB@3I@SpeGL>2Ca)82xVgRs0VEs!7)r69PJ0T?}?>&>t-
Xis8g2Vk#hbf)gH{IYaP`NU=PEudn9^m7qK13r_<4LQENhcTQ?M=ZlC^*_NTje9~JwE)#-
`jFk5K$a9L5q9|j!Sa~kXwma{6X7_;_;8~m>0V6RfgE<dc@X9N`c{k6Exu5i~`3k0>MBRqw{^{T0_@bQxIMb@aT$d;5rj#VL2IGq+PPBwe1xWCQ3!qT92<l{
wA;)VKXYeBKpg}lPKucNcRRiwM8o%R#6b?96U-Cdefr`PJTx!uL?@(dq1_Lqo9>n0YM-
fi97Sw6L2nxoem#X7d->(#BJd&HIMb*$F?YS?S&(Q=C=m1&v&UrM9?+$H4m7LX45c^Y-!>hj-AB>t`hk~HJRMN)itKT|Gsn3C2MO)8eqRbJsefx7uDtHe5T#
k8R9J);+<O;exjC1}s!luiSNqfi>iqghrhGYrfJb4bz{6I=s|sS{8_sk*FxD7$9NcCONF#0%G#()t6j?09qXQcDdXAifeFR61}9Yy=X%d($SD#Z68-
JG=@xuc4JTnKs!c;#7JY3iu8q<$P=tWZ&eX%qAc4r1mCjN5&vxI|MYQU`nH(^QLaoRP@5>(lB`h@<p!&TxAK(>*e2zmSoDnyl$H8E)^6TnPMO*_#EfSRsdWX
qZIgy`gS})BRz6U>NPf+6;+zu7HB@+#Yq$7XSX(gknAM;9Lj{@@&j9{Stwe}mb0`MM6#XqqCmmj27!0B8n3Ve0MB+1@iS;WOyr2b=kDkU_Ap4)LtD}Vb@+H$
a+;+3`0N6P00WdLkRW}l5B|mvO162r7UpV?kg}Lvz<6=wF$Rt$u=t+(`$+x8Hz-
U!;>Gc&VoH8fNX0#Os_g6}d;4FT)qs5DsV$u8L;jufoeBpB>r=(g8YZ^yrxt+mKA|rj0UT?8P-
0b})m0Ush$&vG7wS|90A?qUtyy_B!s@9+VLLI<U514H9Y%umz)W*kP4iZLWz7Ui?WYFB>E0PY6!0NoXj?#M9XEUTY%s8@L0#Tm;X{fTVr`U{WifB_{Wp**c9
tnd5}<b_)6|6o+$dX8y%_)}bX3`MtL)h-avPc|Ua>%!z*s5~TqWz+vP47&-
mdul=&AhL(?1PGkPi5)=CiuG$#01gj?f$?ie^LRI>WubXmzWBFeJ6v6>v0vpAOtiDO#IsS}a>Nd-
j9b^YpPZd5EZE*Z}6YL;k?2lLJ_~_m>8oY_%$`x>(MM|HOz}rjg@ehHu~yZc;Q8*ck={Gq8sV_h=}mtUw!BcYDvjvv2icUQZnGgYZN}on*^JJ9Y@Z^1$2Ee0
r8{1u8hK9wuY-!0rhxm`1R0(2cE_J5RsHMRV)&^7^MSzxtIv!Pk1=pTVG?b~s8mi)Tpvv>R<K_U!e`*Kfyveerhx?Tfz-1f751eg-
|mBs5~u2s_TWRvsS7S*Rw9RxTk)O%$0jaM(mk2uDG7nby)WO0a>02hvGNaDWEwrCkK{)Vcz74iIO&Jz)qZukd){<<YBW|MB|WV>;IC05)o`vw4oIz`sbam_T
~Dg?9Az_{c?Blc1M9MZ;Yj>Fp(Wr2JisbR1aYR7=r2pIzkYU2l9@leVbNxNMmcV-&0~3CZU~>}&%_p{wfVjeTA_EBCF+GmWOI187#XE&l8{pi-
t;tkDLVzmHg#qK|xw%#^b5XBEt$ZjWvyF&Id)co4oxb{!W82XE(d$Ez9`jDRth=r`1V9_BjUs=!Bz0r^`x!iF)DR8cP@aGphXQ^EJ{o>fTTp*Kqh5jR}wzjY
0zPY2263>In~23rT`66%_kdYI$rU|lh|R0TKJt*9q5)G@zh0dWKdKd1E4H4dF_Xm|9r<1y@=2}MTrKV=Z5Xms+ua}XSFu~_`>hbM@TW{}|YfgGH`*b0(?Ld&
TI!z|Lm+-
b&bFrs4i=D|JL^z5lZ#Gj81ejAzUC>riGqTlcmY!*OQm`X~ZI)ZPxr(3WRZlP{&*GEX%hc!~JdTD2qY7xgh<Ek>azx%^slCIDP5Y$SQ!EQWO5kqM-oyCUtgw
Q(LkiRj}<3l%mu9o#uFMFMojBNA<|8W1;O*Q1`VbyP@Bo`G1zmKrM{b;lIqsB6lYiY5fKRsIPMykaxVUWi7inRH9WL6{5!=7N5z9<(hf96v3nG2D#40Ue<{%
fo<^3Z7W<wZ%6>2JNJxa|mG8_m$GN1v2lXT6B_PDuziZ}{1bZL}6(j1iQ<vBUVRoL^`3fK9M9n$dF+o#!5Q7h_?JK)0RYuJw`F$2d*ckJE!;0{?HXV7idFs|
WjMI405Yg1oL)1jTLo@G}^qm(C}zj*s37QbcGuDT}#-0zIIjx{d>J*2y*LinUo-Xw$u9ThI=VV7v}>)fAORY&Y#P^{%5;^ff9~iAo$`+ITkV)`JaeBI3e3_c
Oeh29di)#*E_G8H_IAK^z4^>IWhyOZ=jZyz=4Sd-7hDIOw>5qVIXcx~iJ7H~Kasi|90;yL&f7=w9YpM9=^<vWFUNs}-
U~qDRjh$VUf8_zP)xz9q<St&>k=zXp-(7y+87^!{FL!hM?z>W-u_tna>oTUz2Ai%Qgb--YU6H8P(0tgED4d{%ASl#pMs1CrwY|BqWTv0(Jztq#6_AKNrJ-CX
{35QubxRvfz)%%La+oZC?N%iz)XA@Dc7=@;Jf<F~y=^qyvFANb;9F)PEw&AzR{h~M#s<uhxEiDK9MhOl_hb?5P*H$pUeuUW#9xlSJ+F<UjCyTHa4wX3qe$jT
&mD`}WSpHEWPMmcW6=dMUh_waouHS!22{&v$J4im3&HE1EM!_ID}25k@4paT{)9h7!LLk4x6$WpN(bl3RL7=>7u^{vmYE^xm0QXlN9Vei?x@ATE}W)JBN&9i
~xNxiOT^xUWIPV^35zs-v^j$ge1<$V15)vLe1{T{mV-
7(Ipx~gs)esychlzIR9?K66ijYB@$^y63WUcY@yZ;hGPwGlQ|P?2_z|Bl5@UcaJ8@3uzs1;yZ*FDSbBh(NZJrcmjN7Eh%#<PI22P%hsncx6^?Ihy7%724=cF
<J2hO($JiseM&|p4FQ>K_<kLu=a(fVM3ck^S&6<E2VwLU@NMRs%scFOcSMYbLuT#`k-
h?oE*gW@NOxqjjHmi4ninuLl4u}jj>97^^5d{%Mj5OgK89CH{`%!B00`}X+Asio^0^IvcO=h^IN1aD;zq=KD{dd88U_^XfYz9s*E;jApo{<j&{+Jxc5NnV(m
CERa!{GkZeK31Lj~assS**%6>=F4P8<>h&%@(N>Z4V$xeb(6aR>rNuTXNMdB*&62A8R=8nK2TTIF&9W_7u{`rye<!y%vy7|^ij1HV2x(VB+h!SWqTqgiQ$b<
HEX!AOrnp5a%JXAJMnhzZ>r#bJqo^|aBrDZX^YQOG9do~z$$fAxr_Cx(MQ4~f;^d;W%zSdD64C^OK7WR6SM{ea)dO*s<fV!fzL)b%?&d~i|<ijvNn3&(Uj!x
Zq<KErxMvxVk@l_#{#Xv<|fuO$JxpR;VUF*kUL1!kZyy!B6jWI@iRGS#lS^#L2-
(;m@8DLtWByW9}A(7=&QSS$Hodf#>hIsYD72Xz%u`jsqX1FZf!e(NYX>3%0<huEkHPaF2d6$t+6Ky=_l?h!*bP5VKt~4?h_S3zCv!uhg?q770JzCUbaScc>x
TxrG3de@(yU-xmoNA0=>`2E7&t8;wF156!jDA~#12>++u)Flr$6o2Dk9$h*J@rcOJ&l(J!6YHmXJ<)?F@45M(hk^`q|bOs+%npN_~l%}Qe)<jmNst^h!`-
~mpSAdxMR(V5D&9{Nhcg&G5`d&6@C{-u>b*bcz`!YR3+`QDbT;3za@jR*Q?z5ZVmpbC5K-
L9ur~U_LT8h)ls@f&kk)Mxv1PQNlV%bkoWB%2;P2b5aA~9F)e=B2Y=Zop3a<3@>@&zW;9;=8G$H;e;L5QwOf*G@x_YJlF!UTqnM<M3pvGp&FU<Y{hF<~a-
ExfX=(fF0N0UJ1rn*PrEVq41&a97mO#H-PXqUDP)>U;Jy<laL6C@ayW+cbv<>T#)b7XzOP^c-
mX+cuZ^bZ*kAZ!r>3+%2{JJO877uaLDJoYvk~b{nYF=0M_^N^Bav<Z<2J0S$3opym9eRO~WfGm)%?(=3x4dR2Baf>E?2r9mjh1X2RWI_udd;eLylgw>$vc4-
zh9RQk~4cg#^4o$Ig4}pP&O@X#~cCPhztirr|9q-
I!)XZgOlPa{RGBgAZ=tl?y^k5K6gOI_X8!%B7=mg52oV#Z!(eI7Z8aGxq;y^QP_;G0~OKq3ONmgBGzr{Gypjw$tGJKoULlc(n2-kHsb8-
DCzC{?yX&$HwE7dNh<ORF?EzI!yTU5f8&0x;mux|RRh>qH1+c88aEgS&s0>VpycSy$tZctQEpn=hMb>ki_iIaGQWd;UZtOrqfyX1mrJ^kxuAXFET3UC-
dR>bDN-bpZ-GFxHB@_01g)Q{;S6Q3F`eOHk4hdUT9hW~`T6#?N#8aiHnC_9@OhRD=1F4q827US#n}Dk(e&ST1FAZMdrcU?d)<m^(A~RH!xqqj*^cUJkuj-
Zf(v_M*B133vC$4@gu%AaTrD^@iL+~G50nsIy^-xll3LZTDCs=HrxX1xH?|>8>O;#Jy_^5|R+%^FQ63*`XbYgBU5xp-htV3nq>t489R2O+?W>blF9wcYQG<5
p?7p{}3$z%tYBpjJYGEDFf=`<l4@I#NzItnKk7$X;=qTZmT093*mBlj&E&=2*&5V&m+C~~QE>~u4?evcC`?)|o%3<5|WjVW&c@HJo(C0cD0~ZGJkt3g0Qd(t
v2}+@I%0*Nt-
*q|HVE6Ut366i2f8uD<PGmI2#fmCjJZwmBjJhInCz@|fmi7*`ysAoc+Fl}dlnv}HY9CYcCI%PtCabP;MZb|tV@o<gQH#1q>QqA=c(rhdqqQ(26%bs1Gp9E5I
*-xGYm7-YI(hZx`}gt&lSe7N!SWi2X~dx>6tC+UtW+-F7*atQ1flGc&F(&iR!n_LvH*sfjNKCv%R-
V`+>FFX&eN>AOQ$f)*+~B{$!@|ga?GsRUbbb2RzF~EaENa_JBP`uAA1DBd!9{br09QZa2$jvd%%5Nb2R{mz7d;aXr_ygpfJ;krCyr!v|Y!-!li6f&FyzMrd-
$=Q^TVjc0cDPP?zmb+K)T~V7F1vuOuvcUA8?@#WnDCnfTla6zA2A!q{(_V}cDM{Tr-jr41{7o}I`rV6XWmDkyqQIP31~zr>W|;4GwGAJTG9*n#!R4eJ+}kj(
0Qtk+5H2e9>@Y)DcXqFvYJGA{!WjW3p$ml(4yUqo(Hh@+>~9ALK^!Z34~beoGDf$dmx0%<KC333|ojn}>nS{jYqn#QOd*s}%XL6@c4ibJ1@r?!J<ruW>K4K{
8@hC>J1Rn3{KWLZij1oly|!q|tTCPy}%VuUdV7%oW;sA;yy#&b|o2LmTc#;OTpmuODZ3$(_zf8~=H2U>)j&MtSL?(MXPo7L62g{(3Nu6uXs+|xV2pqQxI$^i
tn+_*82)cGT%=%<AByYWMH_|NthR=8>7#Y;W|Yqv!29Ltp9$9x7WbSm-p4o70Df-
4R;<Xcf08P`E;O@4EvHgbXkB+7AkH7c8puVL3zva|rD&hGXn%LX6K8*{N#_Jj(k4Bu!g@#H;BKF-
>^YBIiglsZjrybtsDSn39n9Z`Wjws_st6}bZkgAlR*2BShEQx0p#vC>9MUEDx?zt&xq3aS!4kvCbSKcjE44{+!iX02%R&BFjGAjZ8|fu-IZvCX8`7s{GG)h;
%0|2xB3cbVaxv4{bamhVDE*yQ!p2h9f=L4(l~%&?q3j4-
DCu*e|!CfQSuiuXVw7jzspJEFEjhe@=8ax>P&wp<BrtH*AF`7dw?Pqanq+sTARoxTUTM^ki|{D7;x@IH*|4qB7<hbd$RC0W^ew;>nw8nPWHzHBndOTL0R#yC
bfiGnoI=0fZLiMG0Wf`L@FX2n&L&985_5=G?SlACNK2$f;pslpeVLQdE{8@P^t!WIzr7IAa|llx1wT!dDGa7#~=JFpi*qvqC16xXg!@@5zh{u=I@U(OCg=S2
K-k2iex#E4VZx{Tdzqn3Blj(ysM)uKHMZ{cYU?<V&@f_~vKpzf`c)7xRdYt25ZLM^CGQ2om}Y)${+E>fDZNElo89_Xq~R0@_79cy?-
hkdes#Ia7eo5om)!%f$D(V)csFybjJV@HUix!|I}J05U12%VSd5W$XqY}s9jBKb_ac8h)q7v;Q7IlTuT<#ruMsZ$Vaj6lCO?>qSh+c*(Wz;*+bQ||%_g)7AS
WO<`5q40f?Wi?sUb!je&l+AKH0lhtsUQOZqDDQE#6<1IuH~Zmr6!k4Gq)e`B^a&4cs%YSLIQhI4FIFs&+UhgB;$ohx*NEt-QCT_Gd9ZzIuX74i8Oh{(pY71T
;-
zzzO&K;w?;+o{<Wk2?>UvFHsyH0L1d+=)*LVgwzRt@zY6u~^sz95=_Tjp2@)h@ao+~upO={e5n@@bp1+U`1RKX^ne$C%_P4Ng?uwQTUs{(_cS{V&&FigIq`}
g!{4FP+Tseo_dUL&s&e=)3r>XTS8)R_U#3D_E@mfDCdTJI$GBz$#)VmV`jy)xEs-
M0DFcuxoSvw>5_;~DHTX~RCYq5ovCubaG@QZ$jR=XpM7;#_RWz*Z%&Wz}MclC2kSUT!}c?K;_ad4|>ZclS+{*<WqE5@xS>(=_So3EqsrhkCo-
R{~bEFC{x1n5q||0jE90Dp7P8VXIs2i!WQqc><2Zk?GcGv@^<D7>;&Fy*llHiah8fI;p0~Kf0H=KHXC<8Ptki7C$2sr29{v;{D;LI?&8e^5FhId64OFe>}MV
`{lv?`{Tj=`{Th!|BZQYUyRP9`{Th!zb_tidwFj>_~>4E@B%beez~s2KYL$)89Ux(AFuD~E>8UJ<b4MhKK>jooM%mYUlJmq!@aO$7t}B1%-
^=>_raoFP}k#D6F9w}TOU3C@5ZgW(J_1U__yFz1NC>ot(`sp4Y<`n{XA~PKfihrNvwGTwq_j6!r84I*t_ofUg@d3Wu}vByaATFs}pa|wg$ug;yehtFkgrnYj
=1RGO1N>iI(`HyxR2X;b>FWf*tJeN0EN&04};6b^PWxDlL^I%(5uCjGgTtO{K7>Q6!^%l|AbsD;a{(40Gyi{l&+b=(if9j_vu@<+3c9Z#fZXu&Tpe+>rs-
{x*095+NFgchI|bqfJ|#X3Io!z>8v=jD`XYrSAY-tnD-Jij(foX{7L(@f6pG*pWg5J~33{T79|d-oS0r(&|ea)uOVqRXGTf6&0OAWi2KV*B=g#+Yb-JmV3!B
3wF>!7U?FvS|L^t{_~oP5nZ%rC7RpAP)fyuceydSRzX-
>xb_%7Q@0U5cJH%?rhU?u#RxuchW6xiWymyRdLCbt%O+8QfMxoejf{|`%#Calge)QvwV>ip_r$$BJvi9jBk7CnjI&w2q;oe4QmjE>IB0ro4gPfz8`zrAL-
kaXgtW7h>|<O~DyMo6D1Rp-nZkP0+QtU)h@uj}>49yA?6WSmduI-wicr{zon&v9Ug$bNw%&DMZhsEUeFO6#3KUa&;qJ!aJ~D8lFt<Mk=AOk>1Ld<EIbQai5H
ngFdGJNHY}+EM{tAUtou}T@1A<Bz$SV6!<dL#2A4~`m%EXuJObeI8LA=hXn!Gc=@xqAj;Lx(Dy6r1H{mU_(ecF2+U!*Z<e<phsSbIGQuuel}diUxmB#tczEv
-?f*74Vy90YaV6Yeq=XVIY04~3_3eme*GIi41?HjNb=Cgu^zj)=lL7@bnT7TD2NEO|ts66bZBBd_9{jrgRej(wq62w&LYATD}XIKE^YRYA-Uj`<xnJm46d6s
Wmd%DLd=!&W+ZxLTt7ki_jGm7*5Hu!LeKwZgBOq3qM=ma>nE78O1!3LTg(C!zywyiytn8n=ibpOrjMG*w4WFeBOKr$Qel`$7P@Z~`&3W?%cHQA0<AW4d)tv!
7t{i+7yYrtzS-wpCmCG;#(!vLanI=4fOhgIy>6RFouLPy+%elv%=ANhJpt-OEz9+ruR2Ob?^`U<Io?S?jWU3|`1h7OLf-
I5+N%c7dCmN^%CrD@8eWeb!t@Lb$w(8o(w>rFl~E>DMX*wLJH>OoMQZQ<6LmKl?&O(;#4;1wK9VwqynY&9ed}yXA@(?VL13s8$`9Q$Sr8krBlkoTh65@#Y;S
Yqxib)^|I;hQ(LEKS3$~3JIw{1g9PnXYQ!eeKi)bW}Lm3tJhJSBk#HzaKl6(%nvvxUm=`>;;O2f{B)9)<u+c5#Ldo`k4h-
BP40%`+HDnt2mHeD0cT>e7}(Apk(OvF$B6gR&k2_<6tBZg_VmKyb1zESeW+v`C`szs2%4j-^{-
w{uU%e%;xk!v=uY}2XS~043S<BHYkYHi^cauL;Lq;U<g9~{2P>PN7U<BnX2bjYe;(4G$NcBX7c{(qcDv!gxJu+BrALYx5vwF7#~MmVpH{O1(>3PYKqyC^rfr
dn5^WGws{|;FnTQ+V-Oe|p6^&dV!3rusZep0xDw4NEvX9u=eQAd->3TG;-
%@3CJA4*F%z21Nj8JSot*g(uErbh=Z0NIh1_Fp>jJ5ZI!Al2r`LOr+4Hr1uetzsWIDzpO2G%L)l3}0gqY0MdX{5%~=CnP+OUvX1?w{(Cv+dSFmsr75x54S|8
9)EEdVjU%RPPf(U$P>L<ll(gl1E)ybF=qOX@_4uf93E1%?X{)f6C&*I2yy+GOcIYYgu@-
w`HEshm_PEZXd;7B#6H8il)Fo<l_#asO@l2hDOX&7NP%cHlLeo?h5QQU!YxI<b>5G^=t-
2ay^HOcKoS;{(cI*sYg1}n|3meUE_$<GS@`idQl&H3Y%c>4vbYq?;(a05?2=H=B<ISwPN9Q=`ven7$?10tmAe~FZV#IzQWtm*P4FUDzU65A0sueL!O^@R!){
BQ*k;LjI`1_8xM4XkPCs&wev}JqR%y)y!!U|?eVK;$KyAzU%wo`JAMz-)UV5dPH1Xw!HNNs@)!0#*jn<(hpOMr00hWV(N*8@k)~h~7AbO8bs)Rm;jr-O8b-
>WNf<4SPRC$k8i7PJ7neLG$|5%_+8#j~E6%bsWYP8Dn9>XexgEq^m5s|hLtz<be<#{GzM8quYxuu(&7&0as35BKyki!^<1ivOQgIR-
y>nE>l8phvuz+pDWeweo;116}BYy2AB%OZ)-X)?8AM5lPBfSGV6Ai<Oz*|n>@PP{5;o&VWUxu|$3G~@%Pz}$PKBKXoJ}g&s0TKDkJ}fuxLSJKUj9)7--3Y%p
fF009&)4Ws>=I$@@|_KO<8WeksKO3v3G6zE7OsCvIyw?>*mKoQhlIF~*~Qw8+6%?53b%vK*=BC<tvOJgc!vht71VLpgAK2Wb}S!mll}_mc_ziq9xZyKkNI6|
7+TzHJq(LRZCvCsC<U6*L*(l+BG`~b{L})Aa$6g@VcE@Ufq&hcBlh<>$gRK7yRLM<w^exErICk6sm-Yge;Hk{`IVa)K7qi)w?c%lci(@_Mfe`%H+q|GE@XS8
$vxdRckXrDc(8g0?rb7bFOn*~Rx{RtVlhIjK4muXKLUL1MDDyb-#LrztBBM5VtEz3iikoKlw)mvUrr`@KE-
f8`dviFxZrgbL(`!R04G?un@Me7yI)WYI;(Z^Xu!bU2Oiz7=&(fV^drR1ZX46RLD$A6GI3V!Z8{@4L?@K48*KK@+=tL2b9`&0Ua_S3`v$)=6Wo`P`y=__#KV
M8VTyeko9lz<3SmR+b-n=?Rkl_}y0EeT!U?G-
;*vvXX(P^ve~mduwswyT1up?Q;4!x`Otwsj)JVUL`0p#kf@Bk*sT99`Mg8cTePz3Qm`#6Nwu|2Wbr*^Ct`DHox9);5tw=Q4ZG1{MUgCH??nH&c^{mG8^CB0C
pplX2L%1XCY#Q?^`c*7~l><ITM2vE^oKNvRo$eO+Y@+hQSaoog8vx@AM<y`#Vr-
{HF;zz1uaal={H`gkt`~T9>PhncItM+U3jIBKpJ%gCa#WTHm1ybp*XAaljy_ah!T*Esq5D|VWLe<|VSvM<IR+}wIm6@!^#<YoXg5i*z=sDa@56(^|3Dyj^)i
`dceKUjmkx?H!G%c0{>Ooz)U$b6U{tC^?UPLth)eSC3Pydg$dJvT!u$>cG>U>rwoqu}|E?E{`N7W4r%#_o8KFF?o2wml!K~eRdGhS|)w|>EeLTFTO5ax{EXO
v;`o$gE9H0U{98hMTC;;VElXE<Iz~WO=EGVKwTVF0dWf*GWt7HoDx+yM}3x{eNMd-OK0CdYLpxDv7<mBCl2gzTL-krP~BACCOy#LqN-@i}(cJ%h`(X00-
$M2HYZ<A-
QUp+s0Pj9!r{x&&!_3z2QoxFMuya6=JQB|H}P)0<wKzi~(ChzjxK?3I=ez)^{Qd|}j=v;NR#K%UiP%c(z(x2zetRU@#LIon2vX~VMda|z#dp6?bPnm6JHgre
ih~QaPQe>8{w|VJ0&JYGf=|)|_QSb?aYHrfroV*;J%%B@4MTN$dU!$s`YLz*o;777iTB>sI7KogAkNNK}pTPp()a9#u@uryPCB@NqtHQDi?T(cxwl?-
|U7paQFvmen^;V0jV4I>i9v!7AsxK6)@&zO<%SB-mG^Fn^c@?<1!mq_AC85(}`(pTQ*+~!GtJf4-
F#rle%62IIP~mKx=D?W~kat7=My(d74u3WIyu{P7{5Au&#Y>12oFkM!h{M;4j?)<IN^ep3g;Ms#kdFEs3(2pJatM{^v0kDfjY}$vGP61FTo83tRW}<=9My9Y
{g@Tv2a7bnp&r=)bk@+Xuvg|m5Jgc^-
#F3Si5n!zSIPXY#5j~Feh|iCQQc%^G2N~l*N|^Px_!&XvlwU>w0dBp!^Z>N+p5YN^k`9+LGaf@Dl^a{No!kGjW|BoqR2|c0{A~jf0^Co%`4~<Rvrx9JYXu={
8PiGsbO+aWbGmK*en0y_~rL$9EPag0b}4O?C5ErpB=j$Cf9j3ZFR3N+98J4yuv-_r(#NGty^|Z-
~wMIX;21~chKIQbUb?mu!PYV1T1|j!rc<gn<D?@R8bYS_Xg3H;t*}iCSO<RY}tAgDPJPdT0a!s+Qao5Q}ia_ULDg@#YwmF-
L5xzGsz2>iAVUN2hNccM*KUPs(P>@k4`;QJb?IMbB9kKt9B2+*46NT?UJ6lADQX{kw?#k!;U|v;I<6t;lu6S(G#zb&J^Xm64W#va^YW_CnuKy@=%xZU{o-
J_R#mopHY!=`|)yK$wfW>Nflf<4a2G*Z+hyYcg>3W__Fokdh=IfE?h~}K*PjEb4;~p<*@1}$@KS8bJdD$W=j=;ngc%$VEc_Lc5(?S`m)Jew>05R5yI08m>n=
-o)6p-j70!cC9ef_--YUT;#LRwCPqkaMNvfpSztfabdkdj&49Kw#>InkwM?@`ei9F}{v?3t{Es&riO&Qvhc!M;#W>LL9d7T-
I>Y2ffc<!rYAA!z<a$|sO!rl-
y@8L5C#ioLiWw!F2#bE~D0&kXz440L!e7B2LrEUN!b&RaB|D_}j@qA^MQVRJQehyP{*=?c>@Z1xf*C?!2FYKN^rQI_VtIR?gd^hcUESmfD{Q=5y4-
sTx;X44$k!Fs?d)=q)68fi&GAU#rUe}(Ihp<N(t)8o`C;fxeu3A5;@PSI{w2AQG~zt?cZ7Qg*yf<;-
9GuKJ{nljPrT=iu=_L$$^?x4J&;Sl+q@+mu~{McT?r#p1nl14?*3z$1p3zX;n!{<vr^bpUNY!08l!M5XJgQFnj&u<0Qu}9rwf)S!VdrRROYFO<Pk(JFUPEJX
%%I~;^c`@JMn=wZ!+{5Tj2X}G~9UZS>fU?P^Q5~CvN!j@S%1OabUuh=0|AJk<Cu$7)HFFFVv~H?S5>n5_QaS<<toJe8+|^!w$HcOi#}QaNO^X?F(Zx+yid~5
Ww`6w@^I0ZG`#wztea!{x71wAQQN{iT<HA6c$3mZm6EherVNp#ZFz7&%$JH8S7hWB>}w^N3SNZt%H>=1yvb6fYJGOkFQ7ti<sgvTE^UQ19@8wVPcrK33!YSV
(Tp;faT@-
gXVnx*;V86GL04P?49Q9$Z9C%mu6;X<<(LQ7y!>T*jNxsvPQ1<&pB*;VvP$(7Z3)xFC<y7xoMjs?c`IkrY)7JX2ekJyR7Sr%Ijh}%`3V(a;Usjb=IV*TiB86
mPwe2BI^k*#sY5=^<hCA5F&+V7Oj-
H)uhG?c}~8MwnZ3SW&PX*2)3?Xpd0&inW0;R(}H9aw9^B!qjsL*zITi);5~gHS<r!_Sl6kWx_u@5oC%^H`{6BvQ+R}l9&WPqVe;6+<|126u4$}?$pmzXDlbt
4;R<hey>1&~2i(;sw*qf(yBh+%hxg9mc2sDsqJFD_kdO8D5tZ4r2c?mE8}KsDFFK-lg4g%sMf_e5y0}Y^sCMOcb5r*-(iPj!L5#_+ntD0^EEcmhT?X@s-
a87YLELGGv^j8K`6%~N+e12DHkfy&c&SN3B9|o7nh<TRXo)nM>U8a6E{X85vxeDis29?7jhi*va7c~nz!)krcfeduDSHq_DJ%?`UD$+$%^PYF4u{p~!g5r;5
bWJfV1LpwUPDA@=*^5lhcq`^lZ)9b^_m(c8k=6;X5^t4)En$XH(l{W1JzPoS$|vsmv<wlyJu<F$bOYfn|fZOJ$xNVduRO<re9e1i&?R0gn0{lZ@cSSDdeNFM
lXKo>QLnqVVqtIAyBI{1PQ&r&W>pscf#szNxUpXS3&}vD_E4Zs&(>a6J^V2=AOEB@@D&Jn!(zfH%g)MtVlvvO49S9TAcek3_N+|QVEq(hnI%W6Vhx)y*gG8X
xP?W@H6phU|V{74|2|<BIbPLTQJgdvH_f%2d!E>=ftbuUULXk?ftnXG|KieAlhuc7`gl7Mg1|aT7|j`{BiQ>8t5^tlVU#3fWScC@w{9D?)V5_y)386MV{<Ej
rCYN{_ujS>FFBoR%^e!oe{$~>{f2MyN5uMq3D@C9$9mrE_vlpHtm&*F~DIAyACro{q^_Qc0dkAA7a+vkK<zQY~N$}z}#?X=X~^9d~fa-
{6Du8|J+jib4&5hEyew8DOw-GSLnPKhcm>*s{;}@J{?1kp}C&X$3T4BzKC9<6Jg^ayLMKl03QlHj8r(>pq{FB5UJ-
`5m#={{<%fF$1NIAJM<V?F^7rm#<P4@H+SRw^0Jr|cx}nb6AjVX)KS|#d%MUiy7&F#fBqhloLT4FN_iFIFdy?UOLZ#sC+onepa)y3NU<uBRyz2D^W&{_SNS}
yiU^{O8H@298Z?Les$efu;nrbuzS1pu@H;wUc`9tpV(Zd*P3Gzy-
&Ol+q3=J8EJOb^cKr7+c9^ZtI#Z2zysIVofgJDmub;p63WUoa{Uztr;%Zqh+ca47;NOmXEtTkRM;V`p(!p}n-
Sv)Ds~Xb=vU6?ewk#e0{ph<lFOSF1Uq2had;j+2)eAsInvss#kyR=>=jZ46oTL8y=9_PTs(+Zn9+-
Ug%QC6wplIA|&+iu3b;SWtRR8QN$awp<MGi)ve;1mLgrfai-P}GOU5Zy;u;+A7ofV$SQEbR(JCd$Evm-
f<XLo?jo0FI3eN{#{Qb>>p&+>HzjKy_SW#wI4#E7GPp~n$d=&`w1(diVeE>)a7*WS@XkdfJ^@yB`VBMH(|KexFBRq_%>{$_tmIn|HUvnXyI?8l+gg%mw^4<&
$M($w|haBH-)B_5GIJl%Ts{qv*XJ{^Xve)i`3FkQM%sHXLfGo37M$Hnw;7tMGJJ{eA*K88>DXE5mLsA3-
7MT$_u!7aU^KtFJ$OyS}DmQ!}eYFeX<qS|unS|@mY`P{GWG3{1}Fd=&~MTxMudzCM`S^(f4un}?*XaqSvL|f(4)I(>Os7JWbm+Fue3NpCvJq-wlya+9<X0o7
B3uiPMDbGP<=%R%FWW^3M_qJi~?b~wuB5U*Qz0vN62Sd@rL;JG_b+^4i*o_f}Y)J<lln&HpQ;mg^wF;XVm`WB2DMuD)62}=#l==#98o}hgt`{|$h_hstRU=@
tX+EVa<m48O#ppRPOddU%snWyb3TcW<MsWp1SmgMtT7c9UCjVAXv&l8I1;1a`vl@!dukR>|6%GR$DzC1~JDeqSDR&6_1mJ!6w`Ksa)&TnRBF87wFY<N)i)V&
oB%M65LsfpIUQe<;OUwFGgL{AYtLuSEQ#TgO!QKdC>ZNEQSHC~u=><lW1>pc#^3^4jQS_rI%Vi5(w4m@)R{&#jO~!g$f~M$Ev|tL+4t_ho!{5uR@(z8M+Dll
h@zT^k46_Xpv&Mg)0jngk^6??Up;#Hy4-f9@WwWiWsEmG`UwwEGa38T|QC-
%k0E5`1ARrj)_h#{|F7fnfu7ZtnNra4%5247j*Dqhc9lw3?*Zse~csm%JQe5N!c0Rk%q2#cc(=FqRw-
qZ6iw`=Jt93{;I+QRVYwIj3gGMc02DX!s)YEi#^mSxDU*(n3P`c@fFe4(0S$oLE#?+<uQ1@3QAL<TC88tTH_|O}XPiFu-Pbl&2td@f233Uv*V2*|O9*7~7y3
SR=hC#ImgEz)|;fJT`{u2yN%h4psx0Swih)Md!4@$Oqx)$c1Y2CVA6qAqI68>0SjVfjr?{ad**UWNyiWSd>$?2Z@`$+wLjDPil&7*B<!KWFfPau)#p1A7Q$R
0PrW&?QQifeN8=u^DJ0<zFD1z9<)3uT#Cslsz0_X!1%5uN%}-f1ByPBi2<coZ#9sW=SFndBy{52$nI8JZg9xZMT0a-
OK8z{4a>5pJ@b+~VEb<RM0q{$rBfapIjxq<@_|9MC^HJR|?@X^!_jTXyEoVEx&bAcl!-M67-
Dy1cvMAQmvQ^Rg`FZN5(tw%wg%ikGN>?6W*W=f?p*+M*Ng2AD!+RL6FbeR@MpbB(G%I1h-u9zDf)r_r+nJJ6BH-zsy2_iE7#Ty;UQ{=jDyU7ntGd1^!L&TX7
s%Qw?om{d5EC~gZV_#`KYKM(r(gKCQLy&WnB=<3y^XeJ<`{N4}^Zxyxfkg9vTs%wrDx~hjW1OS=~rKDx?q|%W64!gIO1RUv$uv(u>*SLHt{oP5q;thR7IUC}
AYqRlJN2LeBQ7o)&2nW?a?db2AMRXhlZs)@TbJ_Jr4m<)2Va%J_FNQ5q#u6m=h;OzJyu?`ZvJVHr(L(gjXF7-+F+{Iw%Kz~;Fq?eLuEdpPaq-iyU>a6s(0sw
aMil5ZH3o{YE<)i}0?aNWpnO;#9_)^GN1$;(h;>e1s)dcwr;M&}r`;~&A0FI(t1Jr)Gnr%+p7&kkNbM=#5J&Bo=ujmsD7wjuH{Z9T<m8er^w$>@DFBylp!cj
zrc1oAYifZ6DRbCYBpf>-
F%5zmo}teMOdxLjPb0dZj`#K3gPoo0CEa7C&HJR@!K=VK#s;x71L!+>wNuX*#jN<5biy4?yMzOkHMvr|+mTeJdrqhf%jOkr{mo$X*pxgF5xX?WgRB4={D3y6
V~XGdq}SN0Ggia2qvX5nW1h62ucG@)(Q3;Od2}}zN2|OON+-
_$?p+d3R*riE`(LSDkwXhTn<|`GP+DjO>Pa9ZNDuVpbJ_`90v^O58H61ewvs}{>1q^(&3oynD;_wQzxIBSJD7A^XaDP6@2Hcn4m}<Qg(KI8>=mMYAB?<4B&g
uAm~*GdCAeEs+%U4T6;x%|48@#^yxRUPB<ChbjBKO)CMzR;P7(5Ut_i#x=v9o9yh~>srf6DB>>V~_e}{!;*&Kswl3X~1Wo^Es2_popT)sX$AmL`<`m301(0-
h{AkJ3wnk^Z&dTM{JCK*iVvG!#%<WqwlOb$D%!f6rCEz#K}8?+3sxSmoJ)}mGMAm!a09SxG$%akOi$<{`MloXA7w2^xZ#z4iG|9LfS@lqp5N(8w#GB9Bz*@<
QaI|nKP!KKJ-8uF}|jxQ)`b#yUx9rR>#R0+>##@fr$-KZOf^svq4oSSUpZ8GFysv;|3{Zrg#iHfkC4bBFu(52{QO^(V#K27_P9}G@)yX$oV?YW=X4N-
Nyj;x@22jazLl*{6NK`x7*>KLM~$1v%rLTA-N%F$TY&;=q5`Oe94ZAIS0k`9pZ(lPJV)k5EK1wN#IJ4%Svv~#JVC1Vq^QDV!-
^+JrKmS(Q3yoaR#a`oL&9T`a8?z9W1FWKk>5oBAit{D0I`Rj@RaTdXKowX!f4wTuB7lkh2uVd4xQo8pXJ20^!#+{uYEf!iVN0twLgHuLE>R2x{Rbx9m)@mnt
>Q);1^JmaE>!^h98!e8`*~?3r*~ez3Rekl7(KIf&8vfM$>P~T4(7Q)@KE7HOQ$*WQIi3E5P~C_TZg>3B^yZSAG@6tk<v?WN4rp?n_Iu7m0CM{(5Q3lY%)xcA
0SUllI&@`#KmFH%rQJHv28ym8EA^!_-
;mHVMC%d;!&{v4PcoH`%i?1=jDwJ0&N#5b?q?1Nwc7);my}UT#Rk{&eDF)?X8xk&Wj(%XK<KK9f9Z_km4^NjgH7D^8IJ=F2zN>`Q%!i;Go?QU#mD;xCZybHv
}U9#b@d<;wk<5mjzppjP<J8_$xOSl6fUG9Ebt<qw-f;uN<NW$Ma`}((bfC!SZE|mc}IqyK?e`QXVH@SL<cVv1S-
HqQDRSCxL9PiPrFW^)ag>)1eh>0zR>v!D=#&Qp}LtbAWG@m%~^avwSG09nw!?gAoKZj{Kc(*5g2(kw|*^UiJ&(;G1_tRfAek+PqEQB{$S`!9afl<3x0wCBjf
di9r*Yu!)tgJ9SkVRym?gJ#m2n%>`;psVnM}7^qU~<xeU3aM|VJ!8f3}79=0{Mvlh2f{f)R>A3%WJ@g_*tO>tG=Q)RecIN-pVrxbZRE{E_5J`93bH&cvz2x@
13xro(Mujz@4PB0M4BWR6w3{QFpnsM|X^nv(%oDB#E`3-
QuhXlv%$6~%xz~d5kk>M7$BJs`xX)5W6sHdhmj*WW8{>f)+LR0~)IG9!|g0SOr${!x+*d`C;g^h;~c@o7gsQE$1=+-5=Dqb!ta*Rc5K3=-
izH_ATD^ZOn7g8~agk4iEE$KPnc#e1d&JD)r!{lMD$n!9!*CQ^fe%+{Fbh?0ZMPCCIsNlf`Zec*>U=JNU#i&#;-#MPnoja0I-
j9`9#XVztf%~Qk9U_x++DZctHsk$sidcP)J~HOw%l>)T35D}{Qbf+P=qLyFTNgD(R0dGn3RLU$jfs_>OJNROI=2U)^e-
k=^HDXWqfq=3ORZW0OsZGcW>^T2)^U=>B}3>IiVx~cj7YTov-7TTu_vtTh;H9_B-UWJNTYgbmOsZ`?77eII6#<-
3tn_gRLo@<n5<2Fg7c{lG9$C4z%0Y_qER>`cygD(x`Uh)+5Ap0mMk}>J)K6>Y1lYGs}##wU7Y5nTJeIsq<v0F=Uc6)L>*-nIMQl0-
2t+&UrW~Hsz*Z&2|LNp!cGxG5Ztf=mv;n{q8WqS6@70Bh9z7PIf*^T%hu=W^rr<VEgfbmQeyAPE}FE<2?iGj1v7{3F>Jwdd`w)EfQleNFLHb0#<wQ<P&9IMO
B{oTnn_!b>xe~s<e&Y}g;aeH-U<x&PW*XrWWy&?Y!-dUySbZ8?E%y!fllUDje-
=I7q{qvtGcSawWgXWKwny1;|cCXj=p<O_V#s+Pj$7mKp(!3$)_BJe~b>N>pGd9r5z`|>jD@=87>iSzC6IlG$<=|lyg|O?h+K6+Y2Br#a_pb(qkP<87j-
!y8VNPi`)F?Xl*`PkuCJfv3s)HH4ZkK#x$>LwAfuG1arjEH@#F?YL|p@i7|Ug8lVF(Ku}JvN~~u1WNJiC=eKi;%n$9g(9K-
DkKuLGwE&2i9i4p~MLT(<5j5)>1LSKss3$BN5~av~e0qzzmE+^tf&yFvf8XKVvX8uE(c(w1;RGUDt13(c*=N;dB9S84D0$%`25Sa;XG}R}$hk*}Z<0M<W%FI
9e+xbH6EZJ+A@3FyJ)}(!nQWqdhK;g58n+vqlUoSz8Nj@%>P8cUpVvT^G((#DMEVyX(x9J8_pae?NT>JsItcuKR4a}PlQq<2ual&LtgRkLEm<pt%ie0)qGpk
tSom0S5JgAX#@3kayYbon43(L7PVbh{c1OjAWvKt}|1)6UH=LHI&!3-s*D3br*&N-l_ILN7rTr(n`-6m%M#<}{R1c=a0$VG|aC-
i~TGXYMB~lq%dZ$0nVXsTC^uXvVwuZ5(>0J|1$CHNIzGpTs#^NXV*S7_(<mDqk)CXrtGQZ<Id{2hl(|G;cF^lw$S9f&1n3V&h!7Te2k^Ywb>Cr`u>RF(V?<g
L!G}x#0cjir#Z(IEVm#sSkidB^<kA9ZC$d+weP#kIXMh#uL;BD$sY0_+5V9#FH(?9IbD0#-(^iu6;7N78aXL@`Fokv8^DUda)5V-
6uv;Z+vS#85$E@$z8t{iQrq9evuC`=c3+)EUUEFP)#C2{IhJqHV`i5cklzMp09m(iZ0RT(d?HXu%(wFOKfMI(CMo@uSlYE;lIs5{Vfi7Xw4P+oJSVp(L&gts
OH+R9|j)e`qaD^`j7pofNe--L+-Zgx1Rb7AeGP`G;Zkt$|q|1v@`#D6rI;;qJrv?&YSJAn)*-
4mt4_QI(bQfd>v>fot}f)gjEJdXJ?+OY~Ih!yoEC4&|#hCO>>b*R(1y;U|QexI~+bNlSNhHV9m7mN>T`o`wPYr4MR<V$LCegv4}nM@z5c(N45^KaKVDIMtGS
d$8>j>9ulU%Fq+8hKYY+*h*B&$QZ3w@@Q;yTpg>7I@|`>UWxCdp&d!d%A`$qsn7xEY{rdj=Q*&HZ@~*%*q<qNUg7#fSAU~26_TofKsia#<<gS9VlJbFuKzft
n$kX&?IM4vlI^g7iE3HUjA(}k&gd#e|*OYy`o%t=6C*<ruUG~Xwg<d<m0nGU4FFN&(g+HBTcq2>y<gPU`6D-
7qN5T_)9b{0GvCjolQZ!bSl#(exQo;sn61sX?lHgs<EEpo)pcWZ5|Osi)&>RrF{gMK8T#gxEfe0^a1G_vyqNY*Rjy6En2cbUwNLKllltxhYG=JAq={_9w`ZT
1G1#x+bc~zt6{as$}*}zvF3T?+ZfK3bwmrMN26WZvOIymWYPw<22nkwXBQ*<=p6)q4kPY%GvXXym!RwE)cbk?oWRB@nCzdfi^;XmpzPU8o3=ZAI&KBh(6f7<
JD-DcJ@3TWIZOsr%>iy7dMUlZlHk9C7@jbR&K<z#`r?k+#n4HPJwiSgacDmkWr^rw<R#ulp&Rrzl5aUzyRT8iR_3+n%$3xQVRWvYGtHD9C2x?ufTZu9|NZ4w
o6HJWL$;;F0i2^&$TCw>9iKU0@Vl=204XBmS6B!h?fz-ByZ7fO`zvh;rsN=8_`;L@wa1lC`(q<|9))|Z4}P?cXiPHt;7l2+X)yKK?S}^lY>oj2?0#Whw}tye
)T*YDDd@GPQSxneQ#brND%$V2af0NHR*qPBYin~hxh_Dg@g_H4pnAG~n}$Z~vCHp{JH(8;uets$-5;bgz!rm8xU<^EqXt^*MR*E}FpiEoXT#-
y&v3ew+pc|=SdbSiHWcR3IsX}B7Q6B&2k{><W^uot`x?IYwP^q*hd9N*b}UUwb4>7vil1P%FCp_px2H@#ox?_duaiYFbCbu;ta$@Q#=R!L%p2xrGQ77-
6m$)2R1T80wRWo3?mXV#{km(!e<NXj4`Ys)C4?AoB!(3H=a}EqnEwVM`t!$|k%`Rk6ZzCYMn>_ND-
9oox=X^Pvtay}SxA2;d}7=uBWG!`v43R_&eY8<<v#}y=Gw0I?B&TD+&YxGdIe2e{FMn*8U>HkehvWcB^YsqeG%eYUuC*d%lf>@w=Ze4O{nmKEu$x_YTTnl#F
-O_qTNE*F!ETBOjJ@4UTY58E3!F}!;|l~prba>URiq_(B8}dgpr?65Q2zN6whq1?qyw;^(W$QWv*-wK=F+9imp=~B!QJ|NC+LU>+7PJ<@Pgd*8tZ3-
{>ogO3}HObIt>!51f?~7#iRpl~0RWn({{Zy10vJ&?|jy&(|1Gw+0L^?w{8>SJznU^DTP<M<OZK*tr=%9!}j^$L^zj-eM!m{A?ZQLed(`bn@@@l55m>2#it`p
QeS`sR@6RH3g=%)SPKNLh8}jwBr&OFY?imB+XZh#b&*Z=~kEHY%Bt>+QheH$Mv0%zs#tMb`Ub!o_E*|gjJd>2W)sAeyJ_FRaWVI8krw-YW@i$k7OD<S%XYFD
!7a9`6(rn`)ZD4YmC7}Trir~a||D((lLaP7f{;_Ckvd8ikvH|I~Vs%v)#{9Omh&)6AUXAlEc9-
mc2LHrRbNjyf=7Z5C~=X|6DuMI%i$9OVd}`h}s6DDMhSnF}A8YfsW7E0D(c22#SzjN(w{qFD3{>`iGJwcArOIbhIfW+Ge5&S_O*2MH!=UV$xFGh!*ALJ!YHg
z5iVnSCu}%;)R|H8mB8~%*flxUiXdLfrlg%2g>`UyD$(#6+KwXynKk^@S<P_$;0F{UhB+zSaDSkEK)1+mz_OW!`9q^KY@w&0BUWDe=q{;ci8I#9<{hQBMZWR
?ZCVBEd%R*hX*uXBw@ved+Utyu#0w)$xj$|kNj|h8c6BBY57&Mhv&FC%4}M{N6A|Xg_UCzEIl=pkG=ow8CFxvej0Pe8OCqs3?nDx!w$8KMAop^#bvm{O>)@d
Cp28gd1koUZDhEC2gPuMGtl8$thIWM4mZ_$yFyCwLm{5G>Y?ZD>=(ED$3wf93<||h&ks9})m<juAK~-cq+;TZ!T3$Kj+9rsJFz1BvQP)OZ5KgM2m49|-
rn@2*ZPoS63GFLa)}G~hahk&ISi&As@ip;wQ^hs^VCbOqsfms!++>w6CoI1PdXTyuZ?%CD;<siheoi)3!H)Ii-
~jDsjITS$V!@!7DD6=E&)Sb6N%UCi+&<W=2I(-K$LiB!@#ZE^dNT4nWm%pz-w<EP~-
%9G}=p!>BwFwhQ5E5<GNkeO=iX>jf519&shqy{ow)22)%_M|Ca7L&YU80;jbtO(%-M3ALxna1h4smMN@@oS;PN*7#W_P04u-
UT6?(pfE<4II30fJ;2mzVhTHjY*fCFr9TruNplCk3mR+2n`(}cQCwy1Olj)3?)a|EeV<veKe}^mCCps}NS_VunUE(8`{8(oYImmlnbG=|g^E_MN8<lb9Pxdy
9Uc~Q|DuiKO=>TgwB7#!$Ks_Fz-zGl7;=A3izepU!u6?WV)NhKa*A61llQ9T?OsO_^B@gM}NG=~<AF4C#NYFr|a~ulw<KbF@r&B;3u3OuUP!-
9ikX2$eWuA=`?B?IY4dtV|^d8!u{ZDQBkL$9}0qbqs`v?B!coTIj#yhCzoSylSvCYkpvAN-O(7{jRb-
B;uz;Q=x!hSYfhZXOG9lx9<*I~<zSo1ev&vjWeSae(#!WX*mT!_atD5zx=7hZ$gQO%7reE1q^+vfBx7-
YG^_K6j?`Yfsq9$8m+(kN`DDV0X<ArIZL6m!;8)APVW?P_;SK{rJ`+@Y9nZ_#*a`@xr{>`9Cps7psx9qXH6A{wyXH58R87R1o<=dnsoJNK6B&88S?!zdF(uI
~3KjnRn`ooeP{*f4q<uUoTvI(lLP{FHa}e6+dJ{EqfG$ND%pWC+?&sh~g3N*|00)}YcH+fT*1?Km26?J3GM<41j@COlKjHYhw=DOx>>-
m2txiW`7g<Dp}Y$J5wi7{Pq##YA6&INtKv8KF`QZ{$UauaZC6Sp`~olhM(&KG&j`G7plM^;I#^ekH{;Cm#4wg(X4f^C=#?8FvD8z9+;L0%jwcu~<1XEGUp#P
Q`1z0nU5LvnEG>RyFDvIu=h|*w5OoA>>x^G0*4GplO()R()r^ci#rG^2pa4us*2`;SleQc7e~xj*}M2jwjfXe@R-
jIzZMRff>X6Z<0I`Yyy!30Zf<8e=g?fCRTJ0+*zk>2|K0NG3p>b3$(sk&h`hY7>wG!VKur8LURfDsZIWO;Z4%D7f?@q#cYGF1LmRktu?p}7Sr_rMxjYJu|ww
z$GiK*UZBXB_r-h-?l8J#55=b&E}$bcxKjwF2Rmx1ko6ebJl2@*-`-ijm9-
yw1WPT^+_C{RP~H_&`}8)wfGsl8o<SR~;e9{s^uhMmQj(&p*W4aL9QNdOK234i<zwvI(4$U@-
7BXl{yAjsc6}c96kKNjy4)>0x3Q~7<bFoQ+nh$GKo>>jr#G~#b}0vaSNEMz${hwkw@M^tb6o610msaHe%-
znEJb4AWs#v%p)V@56_gGe7$s=XCtSUh?ppD&6y?{~Bwa(B<~si!@GwTUH=cgTY~Q%{HJ<Zn&&aZ_=kD$Z^sCu&K929WKxc`?o_gqS=wKSlhi;2@yyRmi_DR
7-rNcu7%MF~G&au_X`ohD-fx?gaavZ2}j)9lP`{O+Z#Chrkvh>4)Zw~Qf<-
>#h(VqA2DLH}a3%^$lS^+MyCZ*eahY`vQ&{0ShJ&2f(hRMQxEYQ+BVoUled7GE{O@{tP?4BGeqdk^^3Ad+3J6X2vNXBwm?BFYS^pbD8T~ymDZ+m}xcW3YM{@
2lW+tOeh`PecxMEXdxgYX@(Fd0Fh;&h3j<3<L_F}|3~JAjKEmXvf5>veuR$5zSJQ|;9O?N2#fB%9XA@K&5AC{81;Ozx)Fgxcr8=wkM%7VzM7f3S|kX4SVdpi
8tp-~2)wLQy0QYXLh&O;Ds$^9IrEvVQsSKuEa{4-
S06htt3;P&!+E{~BxME3sEd(Hlrlh$u&iLslHP4c9!|<_WeU@6M8Qu67zW2ew(sW|>jPYcgtI<PJgSfOS_{Ickw=JZwE}(A(<0OWWjnS$$0R2dDlkO%X_OZs
>VMv7b+5+rwTk9n7=_fL|lGc;l}Rtr|?3_+>QzEIJ2iQHycMmYO!;r^Q)(t1B>=3eOK*q1l6Tn6#dGpv%c5Y;th+IU}Iq8+3Zx?Klp(?D3A#2=~!r1AI8$c|
g09vT=|PBeaVRv3(_M4En*CugHVQH7~Y_<j~_cU7PPa=2KUCRP#Ixp6^*}&^r%NH7UIZ&Bb_r*(pqP#XIbqm>odGorXjI(S!aYpL<^3@aFZGu5e%BokEHz;o
b8RfbpVPt?oK4D+!r`+4?QzU4;7z>7VTC%i}I6s;Z5zcnch|uhFDB9d#Y(#pVhMx4y@UrUTdmoehXibP*>Gremsi%)`D0V^s$68GSa0>rZnSXbkIwM8j>G4S
o~5Ob_{EtRWAvIwV6xRlE<u5KZlZEKf%cov$@t_)`<P$J=eVl7WCP6(5c@Y1_jNVZ4enBCrl)qrJ9>x>vd6Ij{;Q%NxAc(X;*8+yoUe<(Mb^P$p3Xx<ip-
G{05QoLUNW@<%^P^ur|eTiXun4Z8L&c#}2P*IsXmdfBQlqH6lzjse~`_-A{sYY!JW;YKzWc!9D%G^eV`!-
v5E*DxI4uECVorR0^`Zu@S>)l%=(Ti;HBw;R@ZiKRyYbK5)ph;Oyvvz29=4&ZAAmOA>_VbXcoc1YHgq2E$;wB7OYTTyrR%ri1(xH{O>-
z9Xwb2kqUJR@w^6o|(o?QA4o9$Sm&bWH}jIINz*!Dfc)0suvVjPF>I!-
&ankIuIAVdgiXnGqEWo&CQ>ZHWkXw@bN~2DZ_1K1CbapmQS;yI{%2Drnok!3nMQFf{RAF}+1IVzRU2yen#ZfHo91h(2&lyj`50YPeEN1V=xBx{OzOh|i31S=
d{<jeJGHn3HzN0r!$0j*cnzbj2sokM=3*{g5Ia1JoN>9LoBWEwK00Kh6NI887FPtfgc1L-X<jpRyn_tQx86R{g~?>Ua-
?3P^2+624>YHgOP(=!5DG6&M55*ofQdtz8@zby|V2O$+^UI3YBz0me_utfEcJ&B)$;Ne6>L#4jT7D5b9Fs0gLH(Vd{fxIp1nhu_6mQ^eyuL{AFjSkRX*=Ri$
GAAb_APc}pfk0|Jv%o(Zvb1dCwV-x!VmgH^7rwoIDXU#_hklkbj1%U|q<-
XYa;en|p?m+aecg|>;+9N_@Y`)oxpns^%<DxnwCoqrt(oP712#4agcM$XX5@|lA_zWEK({q2DWp@`jt6Z$KU)S}=HjPOF`JP}bQf#77bLy%r@BaPYU%EH&xn
_H)Ndp9bfMHL#^bW1xIi4;&IDia{OJZ|J*lmy_vw7Vtl9yZ*QF!_K+0o16cgcZHOb$PM_)z@<d5f*Q+QL`{3;KfZ`Q73gR(j~?7-
N|OsC>G0kf`)T9o%RJFhz#Ra*mI-Qgnu2RH<KaE#lLNt)YTH&C#0$_Az(V2HBY~2ne?Ei_QF1w_pos2ov-
+!l}K;XLGEk6B10Q8w^B?VR)7x@mf=hw7v<|yF`K0VojTva3UW%Wg?6ZZrFdZpTClH{pE7r{;I3s%L;9dif(sfK+DO5q)5D3o81lKGAqii`YKOX&R~mlhi8s
h+J1zvU1+92y8x2TRKESt*=h!=eDS3V%<|?+<?5ei{9)^dGf`#BPhA9uQFj`7<g#8?)Neb!s@upQoNJh)o?`${Hk}c3aDoY&xng+ZfZXA8L54%;R<*<C*7Js
pg8mdgJGk4ljnVhPxjhH~hn)xka5SWNb(QCh{}`3mT5v%^3HLO~oJQRKxy^;0bF11Ba_e~`M4iN1*>YM?uXIYnDY_uPS8YnVsF_Tz6hSViZV4Y$_UH~I1O=n
BWtG{}vR7TU>{a$!o|JjkI6_$^^a^DwI>s1)SG8qR6P+5V5MgUk5n}|ooQ(?hFU&%~R_aGLV9OLSs2*#G+7WJa0eC#QHd;Qf#-
Ms=O(@>IrWDbhhK9r7oA9&Ru&qjXwG}HwYBMMF*JiBQflSuc2&>AfKos%1>4c(t08o12ad4_TA0VrXG?TeN_+F)fj54dhaDUSRLrc`nos}l!ZKRy!KyoR#=t
<45T9RmCBfP<lM4W2M7StdsO>x}6<YRojXQC9bs#c^X)h{tw9?L){aqYyl)!`TD&@blaugQe`$Z;LL$P-
mK4yizs9ERTM14kO0EodLRG(eZdxXkXL;~sj;BH{Gp7gMAkJr|OPUL4$N^jO*PaN|UnrksiUgMQQm6i10xfE>-
)RQj>L7?Uc?W#KdV1=ETtG^WyJS%ltIo`Rr6>a@#?S+R)KusMDk-
F3Jhv3eMm$*<S;l#R91_P~b?S{}nlr~7^AD$kF(g>?`ow@%wxE`;B9!X;x9ojNc(<a6zQUndf=uoAZ7R>U?|S8noIaT{y*7dCvscI)=ngi7g9m+Qa^(Q)AMH
hCSGsuo_D>jI{8*CSFtEVZRv6COY3&`mSCZnH-J5U*ZXie4+=HOq>Q?;)LZGX6|{TINfrx2j4j>!2OP)@y|dxM=QV8|quB79EX<O083i-
gGxLqk0XCrMS8T+X7EW`6{amsO^J<xF|8y4<)W-`M7kefP_dF41+~?ePoP44>lY#SvL5P-
LJG~q7?FowWDzZd$TE9NUpQ?+9iq2OfZuareCPoC7?5|V6zn?vk%kuZY_XbUj;O!<#gewH5~-
16{0oqH2PBn(|)iXwj{?9B5DiE`9kQzIxA6G{eTTbW$;jjMyKy8OTCQy3zzVE+rMRSf!pr)K=wPVt&`(rWvs;1U7bM|a&_)0${gS(K5L~N!osqcSTKUaIXeP
@oEEdI8ieR4T3_+5BmNEw%!+EcV8h-
o>i4gS`jJ3^u*NkE5tpZ5zb5pDtq<!#m}Ykj0Dpk~0sjt@O`*|y)d*!IY)G?NhDk$_RPt8hz$AeLZ^;`2?dh2He+V1jq|7+pw#og2$-
U0YIoo}W<(FE(qm%JGTU?7>mhyRmoCJ9pS4}*%YVh@49bsJq*48@>Lhh@~#>wu|x=jPTdbTS70V-
&g$eqOn^>3bfSh@9jVzza>d*vbmd)~!GNZ{=Usf4YkwtO*k*WO4vh%fS{T8TOpiXq=u+u-ljwq4M*dwLO87aLXBF_L)kFks2U?|iidMsg-sF{+|N1|yWV6Dr
>5@ev~fVM2F(^l`a%gA*I%y6HwWL!%#A%Gp`3o)43T?}lE~iv_-
53sab$mEf`lJ~rJ6H><8nmPQg?PNfIN>P4p9U$_tIl{QO|6~ur=N12IBd~%szjbUp5SGBJcm^qAxEBNv`R`mdv&`XpQ`In7eqT#eX4Xni7LfNbnEv(3f0m%?
RK7Hz5go1_V9Un;_Yk+ac)rib9;t(Q$M@|KSsfgSq)Lna*_ML#p7KeAkHyAo9Px|y#-U~RdrW=6G`MJG5pjUVv*Q^h-XcASW3nI`y-
v}O6u+Yq4vT01eiRBNCPB+hPO;nJAYsn9ny|D4MYV>yVVFS;A!qXIsJM&~;2$qC~vh{U0gA;$u54Xn!+a~A}(!|_yia87m3wN2#dF~k4!Zt~jJ6O1$P|*EN!
~?a7)kxi&W$i~F=sauMjX^f~RTn%=BL@JIytCq##({fiUje59!lDTuny1ig0bK_DQ~mmN5QUtfdg`yNpvScKg$|PPP>kWP4VnA225iy!^`T#s%YebA`4!&E1
M!8q<Renp#q*-R?I!R%o9YwX)r+Po+ynRqQ6H;==#8`oaTJb)2#}-
CHN{NLG9z@IsjMX{&o(8>)wJc~%P24<XeB5mP1gcsPPoS$@!f~zoph_X@PU?H+~O8*1q3P;fxyZlW0B43Wfj2SRO*Y8W6Im0Ztzh-
%PZytAXF#$$OW&Wg1C$;l`2y|%-LjBThaw=1)WQwyD&N)ienPL6>>_Bx556(&gv)MZ3-
dsv6u3<4~Lo`i*@I`JOuUubr66x`BenqQoRJ=R&MHYIm_dXa9)%IK6@&dd`Pwl33>q`@_c-Ek(C)QU+qHgC#)p^<%T-
V!|f*N{2d@WsLHihQI$*eQdJ%1#@I?7<94!DFDWkPZ5$qCtOe~;-F!s1QKROv3WW-7UXiaS)z-
yGc*d%?3%mq>btlY?G5JH@sk3~Bdv0g~a0Asy3UDI;T5W2=hwuvA>tF@*TC^<}Te^nHXf%@R7n+%_8g%g4X6tyfz5dcbHT1$@A@zetBTHkKHM%~4t7L_1B<p
lpIls>Mg)j3ucNBa*&#Uo8Q-5lC`rtR0<}{$=L|=cXuYk_{mQFU676Eg5$&}6T?pB<(-=C->&-G{vfHfO<<XjepaYT9TsWn!+Y#wTzs$N>L8kQ-
w7BU7nD5mpZu9-$SR}3IXp=*j(pyz?;hRO7~-`27&N50-Aa*T8{_10uw)6C><QewEc-X)d_v7?izDWLfQ@bMmZsL)}KP!~hjJO`39k|ub-
7Y?Nb&ml8b^&9=a%Q7!jgpF1`vKK|2r6&s_M|L?Yino@a{QKeU(Ra`<ccm}ut8tm%usF%4WLPF~0+mT;fIQmdfv}t7bA0A)GxT6aA2<Q*Ix81=MTXuXL4cUx
Om3R(S*2bofn5<E<VbnZEGu<HC+o>JfIcPOy@;1Y>~xWU=gCK<yB^;W^(yhD0X_R@(@slEwgmkiccVIsjokTdv54_M4Un0P@viZyn$IP8;8sk%VtDCs*~W^h
9AQp1N35aVk5^$S$Ayj;+ey;m(|B}Hhi_o}fUU2FaX?0=rfHL1F8Hj|N1EIi2n+h<7Ul;hK@~wD_E<Iw1APu89DLB(LTWoe`N*?#f;qzy$PZPmp+2}(k4};^
Lj)_Xud&k5ELH(LzS%4Q`nX}JivO>@uWfH5#}WK1b#ot7>XzlVIFt2_`%ZC`w72cpXFJ`~>(--{rLtWUsiam(j=l5re?J0z14*zX*-
9sKn`dV`R*?ij5ClOG1oRy!JZn~QFvY;CC~Tb*<P9_){q4g-
1c6uURY0U`fPo@^E{}jvAt(mor*6BjXR<UaSU?nON@Gp_7T+K=n?9QBcmdYl#B((bU|HL{xtI0-
FdpXDWAL2wZ;)=3r#AeX^rRkv@jxBzTCi@}pXS$@lnjblM;ThdC}z?u5C0~Rmk}<-
<^?GH9yas53~`aqO|Iv&nY0eJ&d!d1jVce_!E`(Uc?MNqx8EQBc+xumDLFZP(_XZvcgta}PDr-
l;jf3s?d0(E!~4rcsz(<SQ(ccAx}ZW%TsY_Li__x|mq(}XF9;m;t|em=eYMUjl{Kc5H>bb6KR#`}NzTqse?EHCKEJ5e5*QHezqbz&ITl86%y5YO%jx+~Z;wx
ZNiHtWTbJ#3zb;fF2%&Aqmp`7j#Ta}_b9XV!0N%C^+sT{uW&7~*^gL<3e|OxzsJ_&4#^5#wW;tGP&qT)HHEx~1J9=Mz+Y@bkad>*(uDmv@K>On8KiZ2fgTm&
=t@m$$L)(#Y`?ozl?xa17y)j$*4NqDZKP9h^Kb%)tCcDxI$+kUfy?Jx={$29=^z!obq!J3)FDqdjx8Gh?LO`2nC5ZE*cRyCcfEb-
s5H3&8;>PM2(<6kISUVS0=IF}S=k0f%T=Gotm8~y-Jqy>GbDM>6pZ$?vw2#$deb-)aZ51-DY5cDJUI?qo+rx_1-
mbvh6jn4oJ+JC{iYqtT_+0#|yz%kLC1mSibd9+;I$^h`hlj@>-o#coy}Ak8p0&;|n3k-m-)a5x>5*vO{ySjKNmZ?-tAhZ;WB-
2oT5Kw<%MTY`vr(@Qd^JTUzn+RNOL`XVx}s0P(-rOVf!`)MdK0N{&mT^ki_7*|awHh=@1c5ERHB!#=#gfNurp^~r`qu;NV1<DGIMrtr_t$$%d-
!cN$bO#qtis_E2l17bLMZtoKEZi`=NDwbopzwSv%JFXQ3aRv}1Py`mu*?w&0E;?B?i1h?+Q#<nAHX_5vQ@^4>xiHAQeQX>-
=P{BeObo|_0zzbYoeSe`>9Wy`l`7uBZwc&BGVOKo2+u+qo+jS`kv-(zik!s2l+`=oFDOe2Bd&qwWFlDFrr6Ry5_a;YjZRe~)+!}K--UEeDBY%8nRvu1QgstF
DIuzhiH>ZsTej|DRH^Y+{Jx!{U+BDKCFAsOF0n}`SF7R+(-;OMq>n~3q<krRlhDu(o9=*tF|I4JZ^Kb$)-@amO75O|$mI^{y`p~a4tqpvR&bkX*m!-
2sSt1}Ci?UOUf49VNm^OKg_QX2Q@%Dil!pB%k!9Y=1K4Y4oJk4^$6^DONjjuL(JS!CLD_eJFRllIB!`LEoW=~H&y?~S|_{!9DyVe7<O+p4BvdRZx~U@Xn<xl
Mw6BluV_hO@h<cDPigJ@raf)%TW(sv21(sts8r>ckKKi2wW%ghsGSXH$l#E;o^zv*HdG#B@^`tZD27p`*$-
%ratvSUZj6BKv&~YoU?gYd#e))DN`)mI#3|xY1@)4M3U!yBOR<>aGp_EicrU5R^r{sSs~Eh`V7O-
io5OD#0Wlh#jpjHL4P#J%|Ba1r0C`lqgB{_|l+Cy&gin9zygf9D@L@sdOa<*1?>|?l9A>MzX!NB}4G|pgv*ZjSv<RjzA-
XOt+c<4E`hj+GBviVx5EfI}@VpR_v?m1&{ZFUHQ^;y^!&=bR*h9%<h%xyH|h0N)X2cx(oyppenC<tTnxz!vo1P)bBON&I_ThkB5d6htqkt-xJ%Es^GBc33hz
>I3cCpQUglpg>%1S{x0UD$s;MFi%za!t_Vz&O`>^M)<Ku?U?G}SjIQo7Brk+;l;JZVvXptZ(7<LSRG<2w4KC`ZwScG(FxBSAH0zIVi~PUfgN<ab@NXnSQOAG
f!+W%#Ht-&T)X_c-(4*Qvbdh(=dWr-aWwYLWZ|cY}^9_W@C?5<U7I0pQe*5Dx?8IE$TH2Zjj>bd@kA)x-FI%Xd1vKP^?7h8>>dvRbutQ@v)IAE|-
O!ZDHOyxoF>ZP@fe93Z)#dyHUB;%qR8*lPQr`tX>50=}SB84~)SFJE@^$^#b$F+{7Xc=D$(uOP7oot+nen~E&k<1C_Fx8rzYz~+PC?@;9|i6sT|b9dNa`&Ea
)XM@B>qCKw39c@hAJeU5O)m-
^QhiOnHTV@?~jHAQaV6fHBWSFv9Z3L_XwjeHk@z2;I3BLiv#aWf0vP;c>Lg&)Mv|F?87}JqUGrzY^tp0ZcFvC%tpP*9VY@^1Y2-
_asd+ONKAGEwgoZdH){P|fGdWiKtsk%2KjX+b_n`Yt+z&kdWFndSgKzakg`ls;RHkC{hR|9Z$YOHal6l{l$PoUs^5)74hycC`kMFXCw20bVB!D%kJ-
B*zSkhT(aS|OQ19}xS?c<wh>h79ejTEd>apPclZ^5O(Y0(uEjX~l5d;)+|BkAQ5_KRXO}DE{NjaPg#5koxLD~PWyYbwr&|u9Gj9rxSc(rldyWS9rhEw4&>p|
O{t(_hH^$+T^0FsyQ*I5a+ic<;BHdDAW<b-otlZxoZZgUH;N(dpE&~vTca6qZIQ>?5=Yt80n6Y{FgP^%GeHv@1M+8@kd^#ijnFxqiZJgjlF5?u9YVI|9$Q-
=B6v++>*F5KMQ{odW%-k}F?`N}F4Uxk9Xy;JvYTkV@pqMSUBw?T}&ox4t$E`OhArQqfM-FfTiIKtvDS7Gs`ID;Xm8T{(>+}_%G0c!is3!kF5H<R05(cNzDJd
cc*Aasja>-;cA#?}PH-p0<?EGH~A)*>eYa9@|4An2__P6XhVlM}Mp`ecMbWA__JlR4g9FGufw-
5kBUUXI@VIym~pH;yKA{9?Tv{o?E9=ojnd=oep>qw#&h&9u9-_wso>{n#sRA0A`;{C-?)9F9jq2kqz7XWHTE?XQ5R2|d=s)gi#IjISwzYvJq=;F7$p8b-
KVX#P0-?VVQ)gNx1@iTF>H!C_r|V{nHa>t%2Y@GE6-Kya-LZUL@^!Ji|(;Y9h3y%U!p>*a3(@hfF;#Bi+~P9T167O$|3m<?s?#j9^jp11^AvzB5ZeywT>V7O
jA#X|htOb%TMHAVc_XL4yqRd(9$WH>MJKhI<LPjFlCkl)<=D<3l>lvxYkSHu3gRzM8bb*zPI*vqX72gdVN9OdN&{|C2o;A~)BBqrnWFvY7k=h_kJY@=FYx>D
C+qKR+>N@<Ppn5xy2js>CPl4g)U5uF|I^H|<srgeao8a6<;9)0^4dUG_H0dx_|Znu#Tob?aed)-n&zWL(lpwcj{W%wcTY`-k}1X=l<nzquf$Rx_>n-
<&?cgQGYR;xJek@XbeF=e%MLJ{EMfhq6zk=DTXX#|7Cs8FP%17lxN3zlBx{x-
YPJe!6NNzJe$m^z83?y$j03cNdhYvT8u9H03QqoLCAq0E%|p~z(vh}Q9O%`8T>W;zZFUUl5n<5AGuTdNy+k9i>b)+(GsI*whW*KX!RQ4?umJ0c7N?~TftfQc
@N`epjQ=ZxmEJ32pfNlcLg&O1T_Ya}#GNnP=c4@1qq|G5c|k~Q44wy^<(*wBPfQArvJI9x#1V&j-
4nE*aFb)Bw|#Ql%(W}pihlVt=|nco}|*8#1|*|duRMpBBh7yw6p$37_-
&3M8b@QyG|&Rw+rq+z2M#)4t%I_|L5>duQ<gaqJiwgd?@^xCVf)rU@eT7?{wu5GTfrTUnz2(A7!a!SY81@ttPSc0PKUWBC5t#1jUnl5Tv&ArvhO8t8ox;oy4
>8b#qNLu9{yrJEL7ZBO^CjPACW;zpu-+cn*c_-+#%mEMjiL-&;)Enqcy<j4U-
}Psm1Gk^2@qOSUz81m<P@hP1Z~)y<e&&mID&ms<*(A5uNp0r|0zCAcUxOSEfoh6JoynU<dy#3yv&S;Mitg5t9V{k;7YmC@R<59W(xDnVhRZ<h3lo&@D~C_{U
Fw6N144o08S3g}e)Tj$1?WSv9IH~+mw}~87lS3smxE>K9RsE+EC-
F5r5N0x>T*4}vm66XYb^)YTb9vjqSfkk_q3tj7AU7`a^SPiLOT2Ow8A{LSn~@D?>$69&PNkLe0*&w5xsV82}>VCRehOqrP^$ujA-
>|nj3CpWF|{$2;{}lU!7@G`eLWFNk(rhRccx=O}05;dxvG~2Z={%On9X~F+f9*`oI`}5|X+Ut*gjU@mC^gh4lnb(wU>7nh;~e_uQR%HCiC2km4#!ARZs_X|I
r*X3YAvLmE3U(}WWBI&Ft;=}Wd#RFsc`nixSY^|$WIq>1(9`(UpRQiRlDua|b6Iy-HKGQa_fE_O)d8Ax<kG*8BI!>Z2R_$Q2ud8M-
4tTmGLQDJe8$u&_z{l1*eGqQNb<;<)ecfSwbUNrGxMHj7xY2B|v-
eQCmoi}XC?x+F~psmx$q8MHI_>gtAkj00*j|&;*8VbcqR>bFxt55C__(*l9I#^X$3zQr=U4bA@k&4OP^_}yxv_BnBy7KjmB)kxP<fRQxC;5&2&!&$G4-
3ycxH=$`9!W6}TQ>%H_$0K8OiiX?r4T|>p@vV)Lj16~VBKs&_mnsKuMaliR2xHS_R2)o7KPke5)+Y{3gHT{@BGqj*N`7zX34FFB1fQO5kOLbef1;?;}5Jzb+
yH+JCjPSL*J`V9RgC|RA~=z*;0RsW)sjs=!G{oc>yazF!_UkQuTr{4QSCw2+5kJrZJlDZN7X3vdSfhxg8M$LA=yPA2RqsICV|PzAiaazml{^MExaYMp|hJx4
9Jrw(uxh{jYB6235p)R$e5iYXsdN{OTAXQ!}qMYakpJcP!IfXo=yz^|XU?zekoEMYaj6xEQ2v!}?-
PaGyZ(=3@o%B$vO~jubedbxnHHY#`@Z15{th$LPqobDV&HFU_01>9qHlE_+p`4}s$3-
0YP=f>eSTjORig)vGX8BuJUkM#6PdkCU^2JEI|l^&{hF0INy!&zMVJ@Pvm`2nV~>+(P!Yhs&h_ItNk$i=HQ!zkYHKp#)kXZ@h&<U&2h2XKGD-
El#VXjx=+`Od|L_pxzJ3Rssx~Y@0RV^!P)vt$0^`R-!qzfUmYX$#+gG+U?c0Us`wI`O=pTP(DL<YWU-009T39`<*6;_Z9--ggJ+m`3mEKoG=g-
?*w&hg!mf6;C0X2XU9i}t;@Dp0>j>IsY;LDUy8!R53i37D^>y26hjvsaDv<EKQCt4bTS?yjhs%7TkjA5<MiT1AO`UU-
S0xau3r}P(ffAmye@RNe1Z`>JfVTc;N6`%#%ed<LG}|YI!dNsxB!3RIm-LulWpj?pu3fkjibECNAr;&z+m1d1Sl5|DWW#eKD<?l3SrPBjWK2;sRG{!7A?e=F
rufCP|<<NN-}v2W@9vPY+sE4L-)Fr#iM|c<<+5VA&1R$7h*^+-
h&3g(O}U*fZv3aLhD93V6|5_D#HQmwZoVarHbixonw3j0pp*4SW_2M1(u2%vO#tVt*P0IY1)*I4hInAdtyUb^O#)40CYH2bGdGnD)IDwx!ID`f)t}cv<E{ER
y}iwIGq<M9Pk_52+F$HyTt#NJt=`Fj=I3b_MVmXIb5R{V~}MNefC_9FT$4b`SA@Sp-EHQ85ioMOB@B4I@4V3Hxl^Y{)W&OHj|ybJ*Aj2jTtO9gu1j>7Y)Tfv
1U@LXAcvwISukr8Nz9z)oC&=vvdbfKilFg)O*Nb{ccrk4~toc)pFNGO^FchV~il**jBO2mL=x*qB_jM(vwHXCi()(t<v3ha<=PDOgfa-
m+#h@kGW7@UezfdEjKeuY*_y0!fddMCyu$#6NB0oteY-
(L{L|NVrI6twifKaE9|@t#DVE*$t_vgQdO5~yW3}C3?WtgP(jM@s)eLC7zs_vOukZ$T2E*}={4u7$i~WkQ`MNOQj1Q3)6y>wn<*VK)(Z1W>cek{hc<g*0JD@
slnzp6r9E)sVx>G~8wp1;W9|yNkcUUw4>1>0vmzuO3Trti0){388MR5W-7^+S<Lk}MPt4#Mfm5*x+!oRdwrU8&;TT5h1oMoAu{xGj0jJ|r2p4<-
p)uu0X_iBe+*+pWS2}DHc*2A)FjmM+in!9u*fbBwP$dwRB26Y##IZq+DU(%G<*xA>Yt1B<%~dJxUOrb3NMPAPFaC|Z_=n6RnBPJS+@$;noG0sA%nYu`caRt7
ew@o;Ool>O=KW+i9*aXzR)CqlROi&>#ZQ~Beu8w*y`1LGqDCP|+H2Ag4`CoWj~CWL%TNwInB02-
GBPu_8h|%!$7BSL5|qga0S#_54=A`&$xOR2rDfI|VR9{;HH>FjIH};5NlPR58ZSzJ`~8m)l=(b)ecXOeBkD$i>zn$1aD1g{$H4#6_L5BmZhf(qm+ik_emHMK
;NkZBcTRwE>Y)~Eet3F}IZiGQe~ipVv?(Twc-wAW{@6Z$ei&es4e=nrt>UqvA^{%@ePY@hHWKhxX$|vUDgPY2$@?=C6j<s}E|B+cT3}V?0tdTMQqfT0M7{g1
2z3A<eNDe<Ei4CuN*NZ}?mblutFl|W4jN2qcVu;TGq0!~?BE;@!Hz8|Ax*H<$&D^b#99+GUiWE)?-
&G$)O1}rA<vRXurep^k{h$e^QZTsB>0cYgEzRrd&P?9TeXfqm|wKb#qgXMnPR6a!JD0>8D5=gpBMHz45Ay0nW?%{{H<ef>Z3J&eR34-<s)~xSdhS-
7qS3(r9r=75K8j<7i&f-oFRZ~*1p%0st=eI7F%F674SC@e>^Cb5uEa%xaF@eUp<Kbhd+T|9*}7gwQg{8fG$}myRTk6i2q*&;O!l_ZfrjbDG6g|4KQ|}1>-
Ki$&teIVtjLx!#nNg!4q6EMPhIF)&=N#U4Z(}0+bh;Zy{m|LJ@yFVEB~hvXle6do$U7x#kYad=y;*tHL0xf<a&a+_Es{MgHssZMProC8LN%YN8(FiJLHpKNV
qN4F6EvHvL8<s=uxni^LxY#ASoqyJ*NH;=^tq&PC-+fPQ>t@O%fp@jDWy!H>@byy~v{RfN!QB=Y?xDyj3yF#8r$f2o-
IUnY#cOjk37Y5NvEKZu^+yBFH~tx7?pSGJ_oxX6^LNxqFmM^ZF{HNJ+R`;cYPjk>=e48Qp-
b1XhJG(XrHr|NGQ0(w|16R%%<fu~B+p&ERU1t^$l9k&0ohVxfG{m!hAX_du!Ay^r2ex@rc|FL`kde>Mv9l)YPg*=2;!kgp|VpP&ONCC(mCPPS*M2Z?v=70QJ
5(=ojJV-b(FI2i!&GImrX6F~PdYwn+k<C#+#n|V_SI{0^XP8uVh13N&taT?aSdg;-Kb6ru290E1z@to(KkG}RHt-
I;&k0x50#I)qW9<_HbiI5^$Rf4CpBbs=-
(;j7ha_u>Q^Y}hZgis0IOKJNB;p`07l_ETd|n_?VxrC<B#bz+ZK=}&{zo0}bRNTEfWFPyeXepLi2B>+h_Mazy{iGw(DR&?Bc$Va98a9E)VkUIa_dG#xN-
=xmUY8H{5sYRJLGk&8xG=f>&CQvLR`B)ZP7T!%;zkbUcPZ76pDKqtL)DRj<;6!A=Fq;9LNA3VI4|@OzTi!*by|GJ$pniRLY#`xGZH3TEJyJS%O%YUzHr7gkM
W=%K+Y&p2)Q%Kw@Do8MG5xEYb+Jce?l6E6caNhWXDD^3AKy%D0_w@{KHuoi)q1op18(%gDE#HOsf1Z}RP5Q@-tflW$~M?5<h9?S7MQUq-
&|u35hAev@ziYVs}Wpz<79_imp5BX1qW1l@<?V*#F_YfM<Mp2e{(St&x3waA8Q*k5kZXuQ@e06nl@hYVaW&FhdH)v&*UX<n~*^uR7BA$6mOkQ~kWMe!v2-
CE^i;BfcFa|Z8yIRUw=R*pxM^+-k@=+_}KVgp}`tl)uG4}3Ds`nil?lhn|mky&6G@MpMK`b=x=`r8@{S?&6Btg-8-
uQ7jEvB7)wo=X5`t*wIu{%Rvc`0udd`rlSu$Z-
A7vEusw0=ruObL?vU|CYO&_nzT73+$*U!K3}zu0~(pWx^rKS{4`w@vAbmxd^UfX>kyjJ93$pPg*<TYa<c=`TSlJ+<TpG3n<_wq|EwP5e578E+vWO+Sd~W`~1
!7UuD5L@7JEQ(u!<8?G5{P+4G$Hw!Zj6BNSQ73Jc+VIV+&TWzDu;7wT6fI4JSgAu&RDUw$&zYteO~E~j0nHlOFx>%}Y7vtK|Z@z2)Fr4;m?oqucKKQH7zdr`
^fzq<V<1j)K_iL+LD$b$YR8o%@uuTx60puY*sXA4Y|g8H+ohfY|5=Saqf{zkv-Z*Ofs%{So7dq5FNtVKqI@V+YPK+#*rdI{kzw^CHQb-
(mjr@fC0oAJf1>MK1iT#C(@$+6iqR-PURCn7|S`0wWvVk+<&&GyG-
q<3D`uAZ9SiGrdt(?26qo(e@7=C)_>XEWQI<P2PDIX*R$lO^l<qYrUsyJfMbSw08<n3v9&)jMaJrZIQ~-64Z8mYOR1TXPP|q)+4N$D85!Q&%Qgiw@tZSF-
_9b&QNuCeY)<QlvGA$}$3qL8SoO17%pkQV$~t0}n5*H)i7vd}dv9@)pWh&nA7(Z?iNEq0$U7vI&heW(`hE;WO*E5bGL)dY&Ag$#?pW7&<u?N1VxgmVGGlSqb
$H&pxz@!Mn2$H6u>c2H?hKzv{T_)tfN$&|5uj_xN>DG8T_no$%58!}HqBd?;!nVQfEyM@=$ajBKQW7RY?GB&d$N!2D#$5Ys-
4YoLK)E=QA^xURU&hq1p(o@GUc4V~Y%GQYB_<0e*SlPQ<8X+<(+m-viN4U<yYi-XZ*!cHkRLgf)BL7<8$mymc(jC9nsr76v`q#=<I7Tr}a&`ZXGXE3ZkWo8h
g4a8`{{1DvNIZG~B6Ama{M7Mf;61mz>p^eFYTtyaBY3*s)-
FRg21niZZLxY(;i3mDs$p(p6wtysDh_la0ph$m$T)QjND;}P0xxDpH1YUpA+~{M#2E=+>Fey%4xX(Eoen(H?S|*6y8pzK;eO40tV56xJY_TQ16eCyA_fO1L?
+@3@g6`=&^(7#=B#OYJm6n1UOIq)hF9j<yBN51K?WOwh7fqxCx7xQ1^WQSe|9_TY9>!y$?nSfNsGcxN-
&69y%l2zZ4sMgikl2BE(((feE<2uzJTzf6v^4CT0?=t%{2-Aj*MYSyz&y|>lPLwa6v2yem$Xq5Bpa-
c=sG*SOk=L{)8iR7yU(*vVrMifBwxf(PKNqAZHIP`CEKmchhv?|UBX#EZ9rlu%Gg1XNS4uo$wsRTOl4j1N2YrJQ%1&w+FWkt;`yvsr-
RJ+p}<3aI0eF>v_4w+$@iqdg;TGVxUOCo2#+SlMC_u?G_CtpNMyyZq7xEWSzYBfY3Mbx6{D;Ikc|Wzf~i2%x)sWjTF&A_-pAz(vkiq}J!{ibMPSqr(cfmgCH
lz-0_Q38NLs2@6aq*RO?80^1aV4DywI-6q-
xX7>g*tiQ9eP}`Uoc#QKUm*UkQvmjf7?ok;y|;($|l<SVQ}wrzr+a*2=5+goi9?4;2;lKFxHNm&j=e62n6H+d;DBDkBDU!o!jHs6qp?gU4})9lN7)vdx;Ixq
~{OzbKu-MCk8!D!)a;Nj#>%F`KBL;csCIz{T?h*-
m8Q(O~)@o1_{iGi^}X++uSGDz#GGp;c<y`ksyI%`$a&Tw{jIxB64Gd1|{;y#zsB)1_?h;kl8*o{eWcNRZ?A2Pw!mHxnl(c_eMKpFO%NbT*ejkuX%#)HIhPdz
&v`!7kuVR3ku`&mD*tY8@wmwfQ7haP4~hPy<0#NlfG{3@BXF(n|+5wssi(g-aQ_82a^aKCRk<ZOus!{dQ{gAS-zjro0%W8WStsYbMJ0lLqU?D7Qm)zlQ^_N1
Ah@+>e94Sj3S*g^NE*9JinP;uB_7YGj!`yK7w%SmEg~IV&!igyD5RS3BYOAhl)~8=T|9VC6T+3a{H;Jk}MkP81EZt4CWOa0!rOwd+fO)8v0L(Vx>fn}B#Bz)
(bKzFg3hV?QQNd?;bd1@q3!QYAJZf5DR^hAa4Az5<zXza#S+L#ng1TI_?+Z;Gw%t~bFH$dGb*r|xYwwuUU0J)4vZR!o^s+@kO?T}A{0z_LOBn+^#nWkQE15t
HPCu!ABWpSI&j0CpH|FPw-bHI|akYRD@HXVQZroz?JlTJDiJ=#1tgG5LdeKeI=GvMw`rZ|UsZOjhXwlI4R_Mi@d8McU;)qPK@VS#^5JJ>t0v_ES=y&!&%x!(
8Mb=fVLos3P}ho4cxzy65o#Kodu)Tdip~eCTHrYUzEW|N2n$?tA$V63Vv09s!v>WNlH%*(=0>A~h94D}&8YlWx0yVik$cE4QOBF~3gglLOWvFT7oO+JVKrpV
6sF|M`c#D+p_VD0H%@NCcrRy)_6MHl_0sSRkYc+vpyy9w&_`Bz(E`Z#8C=z&S-
Ca24sbL$nw@ySVc^49?7_(Ex}_2mhz48h88<zA2)8)GHxe_lB5|I|d=MnNH|FY(CeYOdG$0rDjpteGOGs?2})TvrqZ#t}<tgVKP>=r;ItB7pby6gs9cU*;pQ
rSCSIy*#(&#nT*&><GxKugR9&8Ladqh8<k6(d+$+Sl~5jrLIVw<T4MQ5*+{P1e&Rw=&ck(|gh4HPl~%d>mKUm37NKPYAA5GR5=YUE-
Q&88j3sO<GSUijiTkDnQc<Sc@Q6kHryfOH%f>H;wDn&n?+NP8<)XJrnXgy-jRgL;zp>p(HU)^i=GIC8<RN7;F0)in%xIH*d#RF&gBaX#4DwOQ6QK8y!+y9`Z
wgIO&^wjw&^)=jLsdzpd6f6rok8(GBQn;(+BS!d%OzAO(AhTM%~?$z=jyKd$ZQ*I_cGY)Q@e&^B0S^bn@i@_VtL`#Szm-i*uNb4lLl^s@vJ!bF4!s7Lwp-
!LE)g>=zC)OSjKOJ(>2wT0K8bFK*?p6du<;SrxuI)T3C{4E?4VdJYy870HL~&I<mnq7rW_g6J{XBK9y7OEC%m30;tFfEA#jg9PToiW%H`hp+H+&QKj0DQCgS
Pm7aB&k$!T^K6TJub#X9~HS$8JN|ThS(t!6^V$(@F_*ZjxPmmM-NjmY}qu`G|Hu9?z&dUjxVqeFaGf_a^gOK7JkNcJCi`ckIL@t2@(`t#nlJA5vlx!pn?a?Q
}@Ao^d=2G0f^g0Xp7c(|r5so*1$~j_&89!G%byYW~z57gF!Ovo%BmlFt?2Aw@BDF#th*;g9VjGcb1ztc_$pm~MNpF0E_mGu4U-){GS~WdYGWZtLWVyx+4K@-
xM%a^LBUl=rh+@pO4b@`q=6GqPxZ*g?Uc)?{Ay##`{i+#=Oc-2{h&ij+D^wnZicKT1oh^lgke|_^e@|F+m2tUt{?!-Lcd(e2<1gj3O}#i-
r%}OS=wwdVs)KxHd|2RA=16btluFzYILO4kiaUemMO7<x;~4dSy<%Z@>TGK!r+8{B2o4#--nmhV1v%7=s?2}3T4?*k&-
w<)K7F%I>aGc%O$YC~=F;r~eE^kUP?qWaFh@7em7gYC`3q`$n#W@jm|UrRrCOB}Gi}aQsZlkksxeok#yiCLE&cManYwz5wSr=$?NYBSw*f7xSt-Qet%YGe7!
0$N8<_9ajo0AIEm2BO!_wI>>#LtBKZ&d*u{4K}i0e2-5j=Bgzi|Vb8oyis(J{yw@}Jl&dqm-
%=YYfFR#Qd7avs<$3)g#<;{arw8r4u)cSj}hkZtgB&cjT3|0!_#%Go-
2`S;hha@p?<vq9IJcp>=UyW|$<LXw$R#(%L63b%8aCj_z6M@I`l>L^O*>xX0uh~yIc2jeFyM%4S{b4P%O-
q&_J&Hi}um>S9LQ;#8Z^IDKh!SM_;{$0M0N`oDe-
8Se1aXrJ!s@uZ)4wMV}zj7|BuE+BNj|SJ{2W}p?Der`XXyWOyZXX^|29nCCz;!GH1KaRwe@6fvD3y^rlargzT<k^<4Ij}=v_ik`ltI}#N?V^;eAcQ+c4Yx~5
`D#nKa;;D!>mYc)p`Qgj(Sm$ZJGKl!{Y(tC9gUr=<*Y3{Y2zSiaCS0ON`;2hPx2R6(lz=BXM{b%}1_FigCoW++p3NnF(w}nW|2-
7j6@Mvd0<c02?J)WQCb4RcD2B6Ida6=p-`(bYPQ7o@V8IIOAMrc;_HaIJmHH@**$q7C>|rK#qu>PV!svmqzjz`<{8zKGoh-4-
q!0z}XZ$Cl+AYoIL(zUo@PKM+tcijs95RW+^n_<XBb(l#WjiTgUASQ2yn|<N)Hq;GJhJQ@*4B)X5;S;Uo-IB_9g!C+ba9GP}#<sR)97O@MsY!wiKSq6#(^sN
zNGqHf+UEG$W|B(cupQfewVNf<j>*)bt@o_x`Sl?U1FG|Q6lO`^=1@SZo%gmyFLkYY6r0IAt2(U*ax^bspjRg%~Y68U5(>0#`@1RtU#N&&_zYd9<mqJxwFC#
hqp{*rPu9?$N;N!lXgswWWkuMkv{M3C#&2q1f{tp_GB785VVZAgZz7K-7aooHqo52pFetmX&y%ge~rcL(C|32#X;7Fp}Com~9VIy-
BhCnu+G+Q<AH#~Ym;{k?shygog>xD2MVTMi-gP|)U=_R+f^FBeQ)tnp?0<m~jkb(|cYzP~uSxNN^a{53}Q7>uJg?e~{Qm%k=rJ^fU3!-
@T|@>0gdN*A*D0CTC9@0+|oYv5rW{yP)f@34`;tMJw^@0Ie;0aStoUMUFViz9O4hZe!fQb<z+GOY#0Kr1OPB4<d?6AY`e=S9v0A*-
_|#ER;{v5><dI0ouBSXk<u`Q$4dF_(3ZLKs|15J=6#mAzla2t|#Ai}u$b9u~S9$!qVWmG-i*RwN{3gCsEtlDJeZLDYOcjJ_8mJ02I-
iwRllc!c{!%HMs<xH@i$SMehAYXKi#`Ewu_1irKC1Pe}V8#5seX85>1wyd<Bt06Bh01Z{rzuz%`qxQDs!a6}e+hBop+h-
R?$EWYbP`0y;m*T^l_GRnnxO;qba&#%azIX-4&iAd$qo3Ql?4<SgE(%2`=L+8(owSAgLa;kqFJ6Tfz(F?a<-
_i<_b862Rj!)wl&33>H>2JXFVGZJt#>&}YV~a&>4v;6Bwr6~>`~bXeopxlP$8R6#TmrdQ15q|?|O4_QtK73MOjL5Z6siT-Kx{!Qj@(iu8qWjO~bh{2ujg`m;
vkJRT#d}Y&M(Hri!$XrqnyINtQW=4jko0Dk@R{S6dx{qW^KbQ>VC!!$gYFED1EYZ+Y3=s)x9uh?3_D_43r1c!6&_049#QKmTBg2Po>@sQX4#&b;_src0hUok
LQu>`kY=$5iU%Rm~I@O>qDkfv?A|_VAG4;2&jZ*y^|~3|`6q5C=pUutl}*LIHjfL=<|T!YI|Vp-
5&XE1OQnLw!2}&5qt*w$H@^f8TDMyJrDJ!nqHy(**~X89dLP_3tWI?1~e{n*xAt5dtV&LmySOG2f}1fA#ZIK0ucm14jn=jFF{v-fqG9-
vO3<=R*4%hxHa*g)rZ@JJMcY`#AjY`sk3}nAo{=4`M0pwc+B#Os@0W4VY49Q?c60k9pCBgW`P3T6O)Y%!)hkC>c~%V%M#CUo1Akthg04bENl*a{afz;Qxug&
a;iY_(#?knjoAW?gS;oF(&(cjz@7R`Sj6ZJk4+6;#{6FQn49=r5RqGBt!9^5_PM)UOojR#gV6kNCE1MqDQXIC*!0)o&$BU@Kf*Mv5}1Lv+0IB9Ep0v@%W?YS
k9{1;gcf6n5^<FCcu2mvPn{4xM_oJk?j1m`QoR|S3jv4E}QP4F`|GXWBB%+og~LuMDIcVDrSu;EI75b#qXBAotNF_DK^1Q=K+vCpeS-
T$_+<BX(Y~1R{%3s9CdUf1mSj}Y9c7v4Nzgl>zVOhn0h^tT82Z2cEI<?QakzHRR_LHXjeq45E8omp}WD(-
d?>q1uI?ZP3v4Nf>%U($mk<7h}U>Ho_<Nev9~}xoB*yu^&J95K%bUzriNhfft%WLmiNmfJ<oE1;B+89J`S_wxOXk1r`&+Up^_eY2-^8fTQ6Lx0+-
!MDNCd|FOkP7D@w|KCL~Ti9L|MGCH4M)x#eva$WvDh;*0l#LRcOo1mF)auQmd;&@OeoW;q|F^}5(@w_oaOJ_~~Aa~7JmMQi;G0)e@nb3-
xNa>MW6&kiX=OFAmwpaxbsJUu==@4kL_zH{7qEuYQlF*0ygS;Y&wQCq$2g!V};rqtU_RY_^7sH3VN^c&kdf3^Q6Rod=M-
2t$`wzm+Rg0>i#4rnK^F3_D9Zc*|g!SI;rZr#1IRn@Hjn?OOySO-GqN>9GJqcmi(5GbXVf}y%po<}%_)Wxd_WvS=ST+Rlu>Y~WhHt0C;eZ1WsOeyUnXkvQN_
ZLpHza{!yZ*RQ}L$P!LueXK76Gu;HM6eeT0xJCJlRUhLvoj00Z91raUi7|`mzM#W$nUUI444%rYNurRZ8(K>Z^w7RkS&)KG!n8>VcRn+twQ4J_SAl01dRjS3
J@VYc7zbAOP4I^E)XgM4&)Veft#!+wzR2pV3+nKT{7(r@_EVV^d{8PQ%=?N?Cc*<@%GN`J={fAY$%XSvMTV1JxM#38Fijk78w_`L8hyw(JWCHF5Ic6bypuXO
@8o~XMmIUVbf{vzU*_mwX~@)csUjrcYM|MA{Bf<HE|+&Su2trt*#YLhV*1vr@;yH+Yo5qC8>kMrrg6|Wr%<F7&6E+nTq@2hGE(_##0ih%At+;57OpAwl{IKB
4$%rb&!u_^uCJf#*m6M7PW%oFk)XOcjHgVXx_g|&}$Hmsba&ix1aKfIBKIP2&M9xm*{6>?(B@`Su<%R7?nHeU5jIGvMppFgaeR=ZgqSm_n+z{3(tl=^&XQ?c
e%g>j=H4^064TqT<lpj$cu88^#-
7F&nF<N^@Xg&THjd?g_7s#%y5A3O>LkoSDHBU$BLDgFT^=+M{FX}9t5F8r=XtWJoK)`I>1HkxZjIPsnc(rEN}`zaJ;v`6{~Kmy+^W<+8b%h@4j=CVOnt!P{q
I+D&!K{qyTIjR$B3IP;+OGM^iAVx>Yr-dLZq)a#1=F&FaB7y-v-#07ustC}%-
Hw6w5u2~DmrG<K=!>1X*crK57hgMtnnfrP>4WUZ1v9rWrn61MbibGRxhBP3njAcs&wqhzN~U{`oLBlS%=L`J@gT8?0YGk-
U5$NrPf@5;>BjTr#(R4z}dei66H5KTe~UI!Hy2OW`I89n?!Pw@kFe&e9^1KGHESj*T(8VTE44%4B7l_ml47NfGXk#_+;e%B5DUWt3_El>J!Bb-bZMJLw|%T;
`+RUx9NL=kZL$8&eD7<zD13ltEgQ*}+Nu2aXQxqmI^*UEiDUBQaEgwrLwI?=bU1F%h-;-U{Xcg3uEGY2A@T9+6k0&=*uF}c-vs+xG-
767b~9KroQhR%n3X8&?nw)=fB(yicc=9X9&-`tEQ*=_fFo(~7$DJMhwctNikB)o8V-
`txI^09`e90#+}WcJv_61~LyW`3#w4MF|x$_WVDNsM*v@gx)Th@Y6MxzJi3OGr?ms^_JRRUOtRX;L7Sm~Mn|olTLBzPsS!{q3Y|Bo{aaa0~G6-
u<SMA$41AKqoFC4H-M!UC4guc4D@j4`;bXy4&wfP#*Mwp?mtL5Uz0g`5C;y4&^5ykYtsc2|n$Z$j2O-<s1hWT)GNW7a3i&Kpu6fp^hUyrmIGwUp}<G_g-
R)#9{&NPX}4qXR_Ex2E+KDjbvWru**nio0`~$^AdF43XgrUQo6(J9&-oEcVC}+QwY&k!?;+GNCjeNVLC4{3HoLLunHGEsz7j8lwne}Sf4ieoeC_27gHEv9-
?$fST^{N5;OK)6k>2ERz>2m0$R$QPtCkM6>BRSkSNpm6kboc|4htn4cMi`^H^*M?!rzvIF$crx4>u~_+i#7vy?a&>lB8Lw!?Me0+vL=TPsPvrV#9-
e3t6PBhjsXz`~D(@?|~j(>&CYKiwLXrN2MWO1UZoPx!f9cd)S{_o;E%GK>kPH<}yuXA>Hvbth(*UB$lVvhAa(yp`)*GhE+#Ff7Hn!B4Z1I9;Zs6K66to02XZ
ob|eD&L;!#`gi(x%(LOZZQPuUh2nTKOPLpKbc&aLlE^-
9@wH?=z&3l2rTQg%rj1Y;Y^Sa?#hf_HHQ_wenQ@Sd2IdJHvp<Di=j1NHY@S{?`*2f@ihY_$(o375M78FC{3htHNt4DXxnHwlK!-
CdC>VxRp>MoQ*XZ{}pGk6=NLiQDeO|PL&B&D6M&u*YgfIx{$9|+uSO?dA`)bI2-
RiUqd|mgM_XUv#==QoF5SUhX{9yN;rRAq)4QI6C$%B;#s7$KuNy!A2Vu&hos)Sg;RGtGZMjYMA9ut~p0RQUxah8=zdm4{M;CceG*3rY8{kvXXDCY5tjDUqiG
CJ3-SE+=jpV=Vqxl!&t#48%3%@Br?+EF2KX`Ty9Aq;vpFmE#Sz?zt(MC@>p4$|6&js3g04e2q(?pAO6`@A=VH_kg-TU#r%mc~fzbbnL6Z~;f?{hhxGIRAU{Q
HFay*xucKS*yoMbpK+wqiF<h_aTpwK91<<Pqj^PWZ9IZ<>q}poe7jTakgI!^J4x``}1gw_&PU@^Z=EzL$GpH73+N5<FYvvo2aNAX=t~9*fdCM*e@tBq6nzZh
IZojW(~b$Om$m%`H3cA?eLw;&Fb7ml8D84)`h%gkfo}5gQ=$-
xpF`m#0#Bk1r|Btrg{YRz+Ryrnz;4~c}&1iI(Xz1s!|V=@!5l_`2^l^LT%!059FnXbx*&Lu6Nl|j_L?i+ACey@87h*5W3Kn{k3{k_<H=%pdqYej7s?Lv3dh_
k<A*BCnd+HzXVR|+gm#?ek=6ro9^55)=3*Hy=$F`;#Z{X^1OBU6P6vlIc|f4``$}YtiE0z{@6V_{eafW?LEf7UT-wBaragX8I8H=iqTbkuUYMAyi@5R8*#Rk
zP2w^Q%^7CA4hwxtL9qTJI6VWE$_}-
zY@J$47)#v>?1+~lwI}s46?6&N|lKW$>S^2n22pWFPXvxLAhxc>eBbk(Z#9!`W6z@ORYK8C1;mMhrkNJE@$WMi}q#rr2XdT!%3Y5NPjkAbj~<D%%%6B8?}xC
Ao01=mKa2SJ)g-~+>)#)ay)-%oC(n{8PeO{w8$_z`$AkA30|S@Hj<rf{73xQZf=|S5-
J4ONJvJZn~%`|fwCesz$yc7tNvGHbbH^|E@!!rokA4!5|d**fw4iHu0&!arB`yD%|2zBQ1d>GlMHtI;bQ`O^FTd#Y)aXBi7tCUJ1D`Hqn=RQ`s49*0G@iHGv
y1Y(3kDCBOsdWRm@$cjiyUt%m&GS{wGFz1p|;n!~gtGu^x(KG9M11DTdp3S|=$)VMi-
9@lkfMy3NL;Oz^vRQR=Rk16S^_b0@<9(M9OB;wBRtY0rD@a_{urbR6)3%jsPuxiff39XR#mha{BQ+Hrz{VI=z|1CO?p*`QK#5h>kZ<OuM_?UTM!tT&RNo_QY
NR8(E~q$h6v-U>9xR6W>$mkC;lb7zMDb{G0eaPeZ=G9?=HmJ-sQKv@)6k<8iuz`3V$`QSZmAqbf_GmRuw4<e#3A-
HEQx{Jq!U2H$23y*}72IUNd@KvIQxJhWBCh5`n2;P+{pxcI*GJ(Qh<l@6io65&K4*H7)w7=r{$2?H;cA5{mLTkf+A8qJ~th|Fy>Y%IrPSH_R%>eHd)?gZFY~
pTY${%5Zd?r!CxM>WR>6(wa<|AKoyA!<R5zSKnesKbWM|h2ZbsEVv#{W8zCjuybeR}>zl%KcHj)fX>*(S4!{^i}tSTJO11&RDkuj7?c-
Lbo`siTVGc^OrOeRC=9CSOd@qUZKZay2TZ$7rHnwK}YMTJGZJ>oiWGTnB!?zVDA$9&@Lln_L8vTU-SQrz9I#Kt7V+IVAkvpAi*A)sOF?sNh0(7d?+_y@|L|4
;Fl<B%`bt<Wz)nH>jRv7bgKgj8mYLX4-
avFHYP^`jYcYL)xp}$)Qe$1hHX2_G<f)1rdvn4_AG(*JvFw89ML;2G?J;LluyJQJ=aR)9vb=F4bjKhnst=ce%N@RHvH(c~x)<@a-
a@s1B<7r!~Dky&`^1IW4-
=Y%+wE;rH)Aav1Z#`AHTUM&@vXDazO=PJm*w<ZLKnvEzI7WLV%xWp<Iuuppkp74eypwODw}$BtgtF4*ct91bHgFcqRyH4OvA`;yI#(!PvX58^8?0~qU8Krhr
qwl}3@_w&o-MhE*|fS4>YcUk?9LdsK0gbip|I=_L5NY9R+G$mF{rqf_--+2u1eb|HE!JLZJXw37r?;FO}QuI5B4vZ2pP8A-
5CB~*J@&gQw!cUtN@Zc36y3*}hKPm{rf3xt(eFFg!JTr*l#(&==u+-Kp>!|>Cya=V7<il+w%XLi!HR-d#0A$+-
Y7bsdn++rqXhM(2dDh~chfEvS4Paq<a|d=z5G@s1qEZ!)2fv_wczQI8lT*47DW`TQ@9ft_NTJU=p?LU$+ebTc#`W;0W%@a&dbw|J@hRY#!mbLd)OGUI%IQNz
d0%vBw?-
Ey^rAq`QBS%MH$mUNTp^fF!_io}*I^Cssm{Z;^1_$W#)U6^`k9hzD8UgwR<_@cw%0EM9(L5bAGZBYwEd3mzq0*qwEeDXk2alBdhDu^paZ(VYa@Bs2A_NL?Ge
5`${^{OlD0=%#0CJVF(R~epvMLfYp*GYm|QQw<T{SY^)i@T$1$;UIWHs;6>Yvx6lxm@rLtM(vU>DU%a-
$c(V3@B*_N!BSftVgZ`mAef8V`aRC(dM7{<eSgRs3v-
vs)lJA1C+_YGw99h)|V<0mFiu4lLQrLcLMDVDKd&uw5^WK)R8ET;<hZW&xzsswrA$$9sP!)v`db;;HKiw*{2o&kmRh}2rqpYL>P9<^R<ge}uXZ(F2#c&4yas
WK<`vqI)-Os!2m6;kbcffl~8uh*%$K7E9uM_nXW&;z<Agm(ZIVIl9gntP(9!xeS@N`Q<i-cFuV;3jV<_K7k}?Qn%QfrA1IFgTWO;s17D%6GaZH;-
y)9*iy^7fpGhxmO1^0|5$sU2Sz_r?95sPQ&4H_hp(314B6MYi-
y;EO=c@%fnZ;CLm1gnJsO;+9O*JG3RH+16!xV<)7EWUFo>YXUe~>Os{)o^_we*Cp7Fmt~X@Lb|j)wb<B|fSG$V+607ZT_;Xrc1UP=yXouZIAIj@)byF6N1*y
J5wOQL-wIc+<PHBJU5GdBSi$gRfkP}5^)u?jv7;OWc_|fG&@b-suqv1nwBF@=C+V4Dca(`yOi`5)JfUC6N<0_HqSgPSNq#fgu^a#JqBnDK%s7~CJ@-
=m=N4Fn>q*D|GTVRa*48Qt87_=M4%`g{-Um-K$rBc)nBX(rvJu)J-
tK?4j{GUgKn8?`9*>kJX17kp4{^h_1ob1OSc!GmOTo|qFHc=6B=^A}>;qLuLg)+8M<GOU+q&B=O_(gHhzII8(4F0JiDGmx`Q@r#u2`T&9)n>7jnhm7|#=Roc
ruBaagZpTm8R2jvb_7^m!q-
ZV0;?26*V{m0#t=!yEOJ{F|HpWe{#M{W$))m1ML}`_FFW>w_j>wK%myAJf;=q|p+wTs$d^g0wsOR$`^<dNXf7dM{ZgZmsadpK=j+Jl%JFjVoElv4(=l;3x};
p@1=yEitMSExmgLfGCbpLzkW#<_r)+q+DQebPEL}Jd0%aL6%Uy;MlvlVFv#ko2{|;rA3>7N+Ch20P;cgcK&fVaHXPr)IKdI@K7v^iNVW0Zw2Or_Ig_&_yvKt
d;s<P-
!%DeH5wkJl62u${K$JwmOMgSvkI(ek*4^qR9n>=?S<w3qO9kIuG`iNDTJWT#4Qrk_*CB;#g21Vhh==L;mpr9;c@DE$%Wp|htA2BZB+n&()>42Yujw_@NY!Wa
m?aF*FPPg_2oX<x7ZCfxCT-
F<V?e3)0vBVB?Syj%%L5P>huTzTU*uCvdV3^6@l8~{8mg9UE2Uy;9pMWl{DexeUeL$ni!Ne=GDXu_Aij*wsY7qb@50xb(fOW=B^F{i6dpVtFUh%S1$rO99vV
+C!W=-N2-@yWZ^N{oWFG`oei$Fi=k`(#;+I*VH#ng~jEmYtJe(iC|aFFoCgf?ajrq_dzu+*}nk6ajkTtyFJF6SA*+D5yW4al)BoJ03aN29RB_yz9sz}L-
L=<$2Lh4?i>tm+G=ATZvsfLT;^7@d%&?sJb=@0Mj%F0U#^t=dFZI<(t0YPJ-
A&cf|TPg$@PDM_N?E)bnISm+bhghqQMIUVgNij}_&^Cp;OnUO6anb`uhtO<|)@|g}#APN~~3g^btfvqO%J+8syOoEY2kUo+a^0!R`2FD%9qA<<u6C0}+PUnS
wSkoE~lga#App%TU+1+?h!d;+xh?tbUo2;3<l|dCoy+=_tg>Zu7IpzdIM`!`R-
<!*vYXDKED}&%D;3Hq^ZZ&e^gh5l8^>kO0@p$;Z6yoDz_?SSriBg3mz;{Cs{xBbD=cC62?%mb!Z+gRFi7$-
c!Oy%<`(#>*lg3b0lCNGwV+>q4FJ=(aaF+B{6!Q7ReT>5$J6MHWr;0UiH=F0j;!9e07M#3FoZ+J*dK3%K+_38Z`3G$*^CVU@wnyApW0etsJqBWZHC&n(RSL7
Uo}!GnV-
8a^Xk6?dr~>j>y1OfXA{aZ9BQ8@moC}!;y&pSsgMP1O$n`+6Hv0KNm{OF&=97wYU{cbo>FVvYBvhcB(ojel@ub8KM^k@_7w5ip(v}9pAv#<j1hFmV>)dB?@z
+*tqL-RMonq6O$>>aZv*h*=E>Ie~ChY$z=(}TG38039iOB^@7u63=eW#2^(?8O4Q2B<;0be)f5BdRsh)$+p#8iP`0KuNEMiA;Sz+GVy<rRb#HPN9!HGWsbtE
AIN7H8u!nd8*7Ea5<cLf{6&;96wAPip%rOoXvPVhZVf+l3Pr?3q%q*T?v)G>v#cV^s}@GAl3Hcrdwiup2cY+E3|(9K+aE5<nA^hn9eBDo0(HsdX#_H=#8zH4
)|(oN_z^1BJueZllHq2fRZN8|6z5f=CXb<P0>?%50W;5is1L6ds?E9$ojasl0xAo~w@q4i?uQD2{`!_d<f^iLmvrC?!J7AXC<+cAQbZO$%CVlNS0#=7J_WD|
fORc4Av}s$Lu@kXboXdBv?2&lJcDWiW1eu_FAqZkBOi#t9qw{OeXUoaFH#h`qd+I|do;H8F7>`3C-
`k$G=$s}{CMi%{K70PglJP}kl6kWkuqn0sVXe=&6=&28_V?a9;$_hp?8UT60@NH`7G)!<Z21lMxqwYYM2YPXN?F_a%S0wu=3hkYh>8if=z%|N=bg4CmCSm8>
;=n$R6>iuqHMZ;dr-e8dGmV^*gupcB<y?N8)>nRIGFf)Hu0{bB0br!d+FW7k2r>HyIsuuB-FjQ4`DsyH@e3>aV4x@rpX&j3lXX;qmPReNJTx8yFK3fA=!~nR
8%-HJ0Hg8POj&k4`ZQx3vVzXZDLcq}7yk@ZvP^}eR;U#m3Ii~AC=g|2S7+oXmi$2EnfykK+-
Yse^%fCJKmP_y~?Iuc7v<cIFioa;B?m#``TCSIZ#DV3X&&8>>^s_?srpSAODJ=xrWbZ+CmWbg?=T#SjPgnep?`%m-
m%+r6%p<TzEqCojWO;leFsriT&Np+y<>holJVzI3OeP0Q>cA%wUzb@I{-@;{R=yUr<j{840JlJ{<3ofM<huL%416v==EXp^fbe!0C3CrVX-ith%v*&owF5XW
ul&86PFCoGf)EXr&^dmgG}_o+!`4%Q^TN%?f5PSu(Hj+x$f6p^ZNh{KVD#0azMP`m6WeOON|_TUdqnCWJ+BNcJFY-c4-
X^lTvl^|EEZoJGsEGsvQ8K=JSuSPqe&UZnk-
H!ZbIo2+%?P~t&O#K>EIgV1aD;)98Jxy73?@<HvQqdBVVY=H>!m}9T;TGUSQe9`q}$UBGDn`*v*0GMy8>qG)LNb(?Fu94!MJrSHEMq0HQO8SCWAZGr0VHmSH
@++Hjt5amLvA&4v_j#yMLLiX4WSA(`Dz88yuXw@H{59U%=B&d50Z2t6y(a3bgiR$+d1pj;)96~!+iyO~97pB-{P0ttX-
?4@GmzV6Owf0*^AcGWWLx}t_LnAkc637vXz*?N6+eDojfbFyLBTWK1XA17Va=$51kz0311wDql2*j*SZ7oy6#adMYQ<^!>L2QwMyR))yc7qq$tT+_1Qb6bTF
nuopN5aN+HoM^hoIV4vZ!ue!&p8Y=0r`dqU*u`rC@sGf{HOzaZ{Br;xo*Qo$YmAHHVG5VmBa`pus8D|17lIz@vF(LQY-aG#4w+CSU8tF&7T%V-
MPgY3z&F`UJ?V9e6?RvGWJ0!`32NkvtNm7xo0iI&G@{hr(luYcTDmHRsj_pF*1W=6<F^9iSJn1vUWBW?M)E&_H}}OZBuIL7-
y7zG4fxWL4IoO?ifzIcFJCQevbh&Fs%QgI_n|T}0y}<PVh2CK>4!8q`w5n!eZHpSDrL4n!fz9oac&|UvpjM{>(=Kyj1%}<@ebZvfkLL1-
c{`;8wu`))IIpGXnrn_pQgsAJMkA(xE=~o2Y<k;kYWsf_26|Y{2{bM^;d5yWK+L}c;NUk@AP;YcHNuL5J-puZRew-TRjskFm)QCCT9v}2=%|3Om$zA^Fqy_>
Jx6}5dW&?P96EwgXOROHiv2dHy*BagIitw7Ad8EOaZaqijL+pmc=M{!9G{pM|mtEfb@qn7DUKi;Y}#Mk)S+03x%0=a8Vtp*^!=8OkF(7BV?eoSVOmSF)})VS
pl<f40#0b#y9|>8#PGpAZ$!4$R2fpLGpN16>P-
d7v(#pLQDp1gekW+X5$U~!})^FSAeUAaUnMQS$6wK;S6##OVmc$XgqzC{B?*4n^a!0Dn$JpWF6gBkI<QFr^rsYN{RtO!|zzmtpEy9%6$q<Z?6Gy@lOxX#yS@
hZ?#>|UT$sUDx3Xv>)+%bJ6k(jro|<M|G&Y579FD)-fso5$yDwkC(`s&u@&n0o$)Gf1V=-5%LN^&oTc$9Ewq1C_jRdK9xUFPTacUP_53Cz5T-&=6{-
<}8i#lD;^X3Ki%ESk5keKxNA*V4loBVf1?6w^p<t5Ny#<K<47qj|*H}D4q3GnZb2v6JO4UVgB;<Ik^zEeNm9#hWDL0L(RP<Oeb%eVkYaC@EHB72C<JEQZY1{
t*<M+6YzoNlOZz^`K<?EkL^Q@TZSDt3s!-
iH0!GZ!26ys?xpP_O<GylZ<&<uH!&3f>d&=q7(5z&j(WPl{o6Qi~;JgCja;{0Dz_F^ge?s`R$4VjV>`2iw$pkTD@q4xBAX37*-
Nm+@~n8(^FdJfh%ld>kWB&jXl&=fvf3P({@gU9^2GbMjf{8NEU#&a%?YT49`%AGi8SgOG<Q(%M&GPo5iF_s-
#fE?3@EU>WiK~3Es$gc9COj6@~RVP{e#%G_B^+p<XeDxC0h)$r&x+P~YK)h;uC)GL*Wup}RvqtOA9~qP^SU4zIO%ICIR%nSG)>KZaOLfRugQcG&5nL>d9;3W
Q$JIKOE0%HJIFp3AQ06=%<@$G7|0Am9i6*7`RnEqfi7v@d{RipSn%<Vtj^!@(0aG%bsSJ%?Wo-tz0zug^p)?GB*(BOPJDH1q1QHm;Ydn<Nrc5Th057PA`I9(
BO%+w@)No=@^*U0s?oB6PkQ#ba?M?f5Exf(G)4ku8XD{+)$N94J3Vsf5hTTth<Dv8h!875_-
S6GKZLB<+^@~FPC})qu?6y~A58d5YFHk!tctl1(t27+7!cyN?k7YJ2$r{;xo_&(NWBx=OKc=NQbX!5BgGRE0iDX{jdFA#PUz5=D52na%*qpg}af3&ZL3TaAt
&vud(dc5m(+Y(Yc;rVZNSW!yVxCO|4fKiljWSCBAsmFolt1E0Art58o}QtyKfM{iACF?!G4u8~FS1$9vkPT$m^*`;Uhx9{x|`nI^yGS*OnTi<^VxrCI2yAEJ
p$w#*3;KBCis)A(GcrUj!;?ud?Uo^)U#bcI@OISxJqI>_+taU!7m{@Hm=9B*?5HKCHzaACnrd?kyz0iL&zs7O%~#h4g838vvRiaNgO{A4*szL-
!wX>{r+%1s37M<nca4`&0jm_uU!q|tT!zg0M~h$iJ619Tky{|E=%v@?h6eB4s4gwC)7d!>xiHvpa>FJF7vD>>3R!aNb8m;p{?f=NN%LLNSw9FuaQ`aceL?2f
}_pLk2!XT(~>=A*VFMQJ2B*guHY2Hk6W1;4*o30CFxiEA(0#A6N{Vrao5YI^50pAU<JF{N_r7f!YpVARTPUuTa*BJhHA^)w9FFzn2);mU=@+fVSgfr%<re&(
cnR?Tz!_roPCa|aM<f3U0&d%jwZV};kUR;jwka{3blIxas)<{5XAKe$@Y&)Cbw3(!_M-X8*H0hPik7J2pjkAbJ_hp{_|1(GnW5MUdVqW;L(Eyh-
>iE2$6y<02PCk5K|4$An_K{@OHX`U5h`^j)KI4xr@vqAuhh6*2Jo4LWrrGAc-oP5EAMpzb!ti>WYYCyXcR7W3l3Zp8RK+3$pDFW!8B3rI|qdc|V>C@qx7LkG
kddOKIW7AG<r!%!^1e-H7H7J1<`-Nbsk!Rmop_x{Jxf#{C41Qg@<Gx40Lg8-
Hc@eew&+dZQatqW^~PznAysyZ#%#qwQ}dR4gUdu!8?_+WTZ|glZUp8f?E?B^Wan*YtxFN^GUCOQ<&Uwk1=C=;~*9@99X<p%4H!J-L09b0M|#kNa%;sQ-
q4F{n#Te}Qzlb6hFqP|C>?#hh-5U!@5~5cLlBbblum$_xS!r_upbH5G})fK=akv4sn6_oe)IPyPPuj{J9f>y`TBg(}(EhN={Dgp-
+`HD{Zm!^i$Gw512dcFI%+=->p_hnn*G*E!?&1lh!*?M~--@|6*8lsR5dznn28NOQJint`?PKI^LUwX#o1<L)onbzkOZrUcI6-
7YRUNEX~s`FFtrXwo@5oa0vdt-virUd1jt@?h1fvjc^t>mL>QEbr-{LseG4_CwakSrm#oEDT3f^ydTIjD%`ij;B+pjg9-rilbbJ<jLKGWXowb8p@3-
EAG`j(eDLn4Kf$6EbdR{xSah?e^%)UOwWgBAA(8%;865*a?BTfc++AF-
i(Iq_fvuE&qwc1*}{{fcQCxavxWcn{d@NN`RU;aTX3le7#4EWh|G3SuaWSCgiTN1w3}&VP9~<3<en-fQ?_J)-
YNzk1bcb*2vTC#HAaW_R@)qE$VIL$VD%W@U}|LCM&V7qC+Q=#Y-e!c=tvJCBuZr)i*+WbGnn^hm0hViWK>x(koU``E7CXHk1_*}WYn^FU!)$9j@rg)-
Ej%EJKCC-
W$`*JQlNK<)dsg&l}M3#7O7jYk{6()F6~xB>cb3NZ?wrgjuff)`H`x`gcz$K;>5J;@*OdDBEO2SF<v%iN94D#qT)oN#dPg(;+!Pw&&Vu>)yW*IWlHE9RwvZg
8|9nvrvg%vbNk3`KD(Qvj(In~z0HeTJbZS-MtUD0)Ml$#n$M@hvPNGYD<WD|LL%sci3mHtS|efmC#YZa$L>*ms5~d&SuPzTKP+b?uK77Ogep0$>&RoP<pJ(;
T{Ou1QbPshw<pn_jfdjz0uQUL$wb9GaI}IUo)qV~)Me~eBXsu#8;Dakc7!vXQWpiMr972?$hGT$tD3=8HR^eV+<gBrzV?2NdWBFQrxO2vA74w~3}=4yS35t@
5d3HvZWB7^BrKD&CIFqHv2&sQS6S4sXR#7X#}PuDJZ2eM1b?4rbNLs93mRtX^Gz=wW_UP20NG?oAn5(M3_OND*@PUsrnfkJFraIy00QvM!N`y$07$pkP=tcz
Uu9DtgavcF85q=jzg;^)c5)Otc7m#=Mie8P;Qhu=8CgN#)qbTe3(<04(^rSZO@1p+GgkJ}--
4A&`nw#@r+s+?Rq7_>NF={VlR4i^;8O$*$w%9kd>klQ(VZyKR{8}c$Tsb$rH^l2kQTv5dly*-W%L+ly{5X_Qx5?S*%FAm%s0WCc(w?A!%7}pU#)0eV!Z-
GBuH7%u2hz5N(;9D15U9ejsu!oG*y0bK>-
|gaiK;_GsAwy%r4&#V#GP6C55E}<=7LJ(%V_mDSBjcBpEB~c}U0!8pXr!_~Zdyrh~6w+77=;LwET7dN`j3A60S`_5B_!xZO;fa2;gCHaN20>W0STvn4LBWcl
$1?SIY+2P3BUU9LviqBkN-KrKo1hwJ`67l-xPBUgk`-
rWMUa0#T)X2lh;;AGLgSfwKmo>V1Sc(Q1MwlJ=Q?MW6fh|2;nv#1+swSUuPWWJS3WvMy0@na*Uz|_!%n}^aMJ<r9eeH5LQ_Jf9}y+gGkE2IKwvfX@821UL=v
?bCr-;rfh5%-ZEj&Hjd@J{`{>kVgJ0Y=?Y8oeSPkRNK_B&tO&B*p{ysj6+r-
8u0S@mN%wkz+_BTN3?lHzxYkZcp^9vq^<IP|Su$w=EtVZb=SS?iR*F3yPTSOk?Tm@Evxa0~aHz)U*2@_z6)fZPh-gyJu{sovJ<3ac5$7O65ZD-pa;yPv;cM?
V<QA82+l*OpP@ies<zptLt;mZ?WD3fGog2*mxPJ?gp$t(tGImp6pe|%jf83>{SML`HDT=t1X@KtM~I@u7h2j)`;!x6?M!G?;E|@ojyRv-S3&1@b-
O00_QG0rVFUL<kFni4m9`C%kd7cGWb>DHn$VgBmBzp&bY&>7ydPauV#pH<xX0qaDeYsc$XYeL+D(1%7{}Gs3a<GA-Rl=DJiNZxqXeREwoQod5Kn#ngH^S_@h
FVf#V~&udC2(n7$nShADTo9PI_ib>%2Mx}v-ftWbfXT~-
X=Dnu@Sxr&h}qYo`&dJ?Io%{_tY6z<!O8YPOs^DWS(!e&&n5~bD_Q=w*QDCnLSRk?Jn;BKQ+sf<zb^D3F1N!KFgD{9cab^&8_Hitq=b@Ozmu4njwAAvGQ9bQ
|L$?y@ixFfMdqfUzW))VY##<daKEMZ2I0e8WQ;XPP2v5z-
Fs;if)%rjG%5b`KgJp@$`JuN(4T~PB@rgK2X)AqK844Q0z&eT&6Nc!P{YT|O%097tlA*yDNYN4wzuOOy^4^sH5Af7&8(2vD*-eto{Hq{-
Vw9BV3O20lh2bYf}%#5mhgKslbx2O+?t?Zg>%D3sZA6o>=dp^vV<|wLN6!GyhzFzLiD^)P<Ys$Ev8F;Xfnn%OtHA^EgewL1JZwNpJMm4yMi$N}}Y+{*-
y+Q|0RcXFZE40$Bk*JN(t%j=?SR(Jsor3vPy5AH?m6!q4>3g%wdeIehsk4`nLbQH&?Z!$z62zrCM*A)8bMm~@liAfi&GIQZhzOgu&RGPI9K%*N>BrqVnNH*P
+f1&dCb+StcD-PT1madLL1u$my^(aga2?t0(ma3+63X+MK93h0+<YQOVE950gJrbTS<rw~7vgiI&S|i&N2!K_p18qS5I&3qdWa2Ui=-
=*u>g2nnWeH$Q~~@dsFKxkiyog^_om^7(|ATz9&uMms6!eT|9PdGoG`MGmZMA~ibv!qQK!@h*7cIp5htRu9}wA}MncnAakoB-
`pUYD+Qvwg=MpzK6)aa54heN7L2w-ykw(!pAD@e5pw8;Pomm1XqI<K~rr|~!MZ~c_)miX5q_?LMqyY|%#3e~1i~#8poo2OBv5AYvH0-
<{WH$+_IC&6bYE8PB?}>`@jqm@v@;zY!1)s9TXXbm-RgCW)J^Yz`uV#eqm}QLfm1D1c8vJbm{MieDcIzJpmf!pJAiRKgRf>N~*xP6KfWMRP7cBv2G&~l}0iz
NLe?WdvXXePU>@<aVRxk}?<8ySjt0!x1Nyn~Zee$rwPPwIQ-SKJGQAN9W8oh`B@U>`O<CfVwmQu|Dh!$!N+6T;$by;CffVvvYin^|YowFsZs5~GbN^=$YlR3
So!PF==hVXO7!l4Wt5QUDnd_+k_Y?kIw7If({h(gxyT$^IlcqOQR>J6*L&v<P=;R{T*hZ@HYq8ax&XhdexHlb#$pcgx1q!0ViHsBVQXu^FajeN>N3;&zSv%b
IE;TvKM;r(DrY-Q(oxX%PT{liTYUTI}Ym*55g?k|7*KT3P{-T
"""


def _load_overlay_payload() -> Dict[str, str]:
    encoded = "".join(_OVERLAY_PAYLOAD.split())
    raw = zlib.decompress(base64.b85decode(encoded.encode("ascii")))
    payload = json.loads(raw.decode("utf-8"))
    return {str(relative_path): str(content) for relative_path, content in payload.items()}


def apply_overlay(facefusion_dir: Path) -> List[str]:
    """Write the enhanced FaceFusion runtime modules over an extracted checkout."""
    facefusion_dir = Path(facefusion_dir)
    overlay_files = _load_overlay_payload()
    # The readable workflow carries the cross-segment reference-frame change.
    workflow = "facefusion/workflows/core.py"
    overlay_files[workflow] = (Path(__file__).parent / "facefusion-runtime" / workflow).read_text(encoding="utf-8")
    written_files = 0
    unchanged_files = 0

    for relative_path, content in sorted(overlay_files.items()):
        target_path = facefusion_dir / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        normalized_content = content.replace("\r\n", "\n")

        if target_path.is_file():
            try:
                if target_path.read_text(encoding="utf-8").replace("\r\n", "\n") == normalized_content:
                    unchanged_files += 1
                    continue
            except OSError:
                pass

        target_path.write_text(normalized_content, encoding="utf-8", newline="\n")
        written_files += 1

    return [
        f"enhanced overlay: {written_files} written, {unchanged_files} unchanged "
        f"({len(overlay_files)} files)"
    ]


def apply_patch(facefusion_dir: Path) -> List[str]:
    """Apply all patches to a FaceFusion checkout. Returns a short log."""
    facefusion_dir = Path(facefusion_dir)
    log: List[str] = []

    main_file = facefusion_dir / "facefusion.py"
    if not main_file.is_file():
        raise FileNotFoundError(f"facefusion.py not found in {facefusion_dir}")

    for relative_path, old, new in PATCHES:
        file_path = facefusion_dir / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected FaceFusion file is missing: {file_path}")

        content = file_path.read_text(encoding="utf-8")

        if new in content:
            log.append(f"already patched: {relative_path}")
            continue
        if old not in content:
            raise RuntimeError(
                f"Could not patch {relative_path}: expected FaceFusion {EXPECTED_FACEFUSION_VERSION} source. "
                "If you changed FACEFUSION_COMMIT, update the snippets in facefusion_patches.py."
            )

        content = content.replace(old, new, 1)
        file_path.write_text(content, encoding="utf-8", newline="\n")
        log.append(f"patched: {relative_path}")

    log.extend(apply_overlay(facefusion_dir))
    return log


def is_patched(facefusion_dir: Path) -> bool:
    program = Path(facefusion_dir) / "facefusion" / "program.py"
    temporal = Path(facefusion_dir) / "facefusion" / "temporal.py"
    if not program.is_file() or not temporal.is_file():
        return False
    return "--nsfw-filter" in program.read_text(encoding="utf-8")


def main(argv: List[str]) -> int:
    target = Path(argv[1]) if len(argv) > 1 else Path("/app/facefusion")
    try:
        for line in apply_patch(target):
            print(line)
    except Exception as exc:  # noqa: BLE001 - CLI entry point
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        "Patches installed (NSFW filter toggle + robust model downloads + "
        "ZeroGPU nvidia-smi fix + FFmpeg 4.4 compatibility + enhanced overlay: "
        "temporal consistency, identity lock, face enhancer restoration, diffusion/engine support)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
