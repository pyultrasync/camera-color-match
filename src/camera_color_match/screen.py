"""The screen: one local page to answer pairs and mark patches, and the command that opens it."""

import argparse
import json
import webbrowser
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from camera_color_match.demo import make_demo
from camera_color_match.fit import cut_off, is_unchanged
from camera_color_match.pairs import (
    camera_of,
    colours_of,
    fit_answers,
    match_cameras,
    match_of_parent,
    patches_changed,
    read_answers,
    read_matches,
    read_pairs,
    read_tree,
    two_references,
    write_answers,
)


class Screen:
    """What the page shows: the pictures of one folder and the answers about them. The files hold it all."""

    def __init__(self, folder):
        self.folder = Path(folder)
        files = sorted(self.folder.glob("*/*"))
        self.pictures = [
            path.relative_to(self.folder).as_posix()
            for path in files
            if path.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        if len({camera_of(picture) for picture in self.pictures}) < 2:
            raise ValueError(f"{self.folder} needs a folder of .jpg or .png pictures for each of two cameras")

    def state(self):
        """Every camera with its pictures and its place in the tree. A camera is frozen once it is matched."""
        tree = read_tree(self.folder)
        matches = read_matches(self.folder, tree)
        cameras = {
            camera_of(picture): {"pictures": [], "parent": None, "frozen": False, "changed": False}
            | {"warned": False, "unchanged": False}
            for picture in self.pictures
        }
        for picture in self.pictures:
            cameras[camera_of(picture)]["pictures"].append(picture)
        for camera in cameras.keys() & tree.keys():
            parent, answers = tree[camera]
            frozen = camera in matches
            changed = frozen and patches_changed(matches[camera], answers)
            cameras[camera] |= {"parent": parent, "frozen": frozen, "changed": changed}
            if frozen:
                cameras[camera]["warned"] = bool(matches[camera].get("warning"))
                cameras[camera]["unchanged"] = is_unchanged(matches[camera])
        return {"cameras": cameras, "two_references": two_references(tree)}

    def picture(self, name):
        if name not in self.pictures:
            raise ValueError(f"There is no picture {name}")
        return (self.folder / name).read_bytes()

    def open_pairs(self, parent, camera, again):
        """Return the answered pairs, then the proposed ones that have no answer yet.

        For a frozen camera the report is about its saved match, unless it is to be matched again.
        """
        path = self.folder / f"{parent}_{camera}_pairs.csv"
        answers = read_answers(path) if path.exists() else []
        answered = [given["pictures"] for given in answers]
        waiting = [
            {"pictures": pair, "answer": None, "rectangles": []}
            for pair in read_pairs(self.folder, parent, camera)
            if pair not in answered
        ]
        saved = None if again else read_matches(self.folder, read_tree(self.folder)).get(camera)
        return {"pairs": answers + waiting, "report": self.report(parent, answers, saved)}

    def change_answers(self, parent, camera, answers):
        write_answers(self.folder, parent, camera, answers)
        return {"report": self.report(parent, answers), "state": self.state()}

    def report(self, parent, answers, saved=None):
        """The saved match, or else the fit so far, with the colours behind it, or why there is none."""
        tree = read_tree(self.folder)
        try:
            parent_match = match_of_parent(tree, read_matches(self.folder, tree), parent)
            fitted = saved or fit_answers(self.folder, answers, parent_match)
            seen, wanted = colours_of(self.folder, fitted["patches_used"], parent_match)
        except ValueError as problem:
            return {"problem": str(problem)}
        return fitted | {
            "seen": [colour.tolist() for colour in seen],
            "wanted": [colour.tolist() for colour in wanted],
            "cut": any(cut_off(colour).any() for colour in seen + wanted),
        }

    def save(self, parent, camera, answers):
        """Match the camera, again if it was matched before, and every matched camera below it."""
        write_answers(self.folder, parent, camera, answers)
        _, _, new = match_cameras(self.folder, camera)
        return {"matched": list(new), "report": self.report(parent, answers), "state": self.state()}

    def act(self, action, given):
        """Do what the page asks for, only for cameras and pictures of this folder."""
        cameras = {camera_of(picture) for picture in self.pictures}
        named = [picture for answer in given.get("answers", []) for picture in answer["pictures"]]
        asked = {given["parent"], given["camera"]} | {camera_of(picture) for picture in named}
        if not asked <= cameras or any(".." in picture.split("/") for picture in named):
            raise ValueError(f"The page asked for something outside {self.folder}")
        return action(**given)


def make_server(screen):
    """Serve the page on this computer only, on any free port."""
    actions = {"/open": screen.open_pairs, "/answers": screen.change_answers, "/save": screen.save}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.answer("text/html; charset=utf-8", Path(__file__).with_name("page.html").read_bytes)
            elif self.path == "/state":
                self.answer("application/json", lambda: json.dumps(screen.state()).encode())
            elif self.path.startswith("/picture/"):
                name = unquote(self.path.removeprefix("/picture/"))
                self.answer("image/*", lambda: screen.picture(name))
            else:
                self.send_error(404)

        def do_POST(self):
            given = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path in actions:
                self.answer(
                    "application/json", lambda: json.dumps(screen.act(actions[self.path], given)).encode()
                )
            else:
                self.send_error(404)

        def answer(self, kind, make_body):
            # Another web site open in the same browser must not see the pictures or change the files.
            here = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers["Host"] != here
                or self.headers.get("Origin", f"http://{here}") != f"http://{here}"
            ):
                self.send_error(403)
                return
            try:
                status, body = 200, make_body()
            except (OSError, ValueError) as problem:
                status, kind, body = 500, "text/plain; charset=utf-8", str(problem).encode()
            with suppress(ConnectionError):  # the tab was closed or reloaded while this was on its way
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *_):
            """Keep the terminal quiet."""

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def show(screen):
    """Open the page and serve it until Ctrl+C."""
    with make_server(screen) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"The colour tool is open at {address}\nPress Ctrl+C here to stop it.", flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def main():
    parser = argparse.ArgumentParser(prog="colour", description="Match the colours of fixed cameras.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="try the page on drawn people")
    demo.add_argument("folder", nargs="?", default="colour-demo", help="where to put the pictures")
    page = commands.add_parser("open", help="match the cameras in your browser")
    own = commands.add_parser("fit", help="match every camera that has answers and no saved match yet")
    for command in (page, own):
        command.add_argument("folder", help="the folder with one folder of pictures per camera")
    own.add_argument("camera", nargs="?", help="match this camera again, and every matched camera below it")
    choice = parser.parse_args()
    try:
        if choice.command == "demo" and not Path(choice.folder).exists():
            make_demo(choice.folder)
        if choice.command != "fit":
            show(Screen(choice.folder))
            return
        tree, before, new = match_cameras(choice.folder, choice.camera)
    except (OSError, ValueError) as problem:
        parser.exit(1, f"{problem}\n")
    for camera, (parent, answers) in tree.items():
        if camera in new:
            match = new[camera]
            word = "changed" if camera in before else "matched"
            if is_unchanged(match):
                word = "no match made"
            print(
                f"{camera}: {word}, to {parent}, {match['patches']} patches, "
                f"left-out error {match['left_out_error']} levels"
            )
            if match["agreement"] is not None:
                print(f"  agreement {match['agreement']:.2f}")
            if match["warning"]:
                print(f"  {match['warning']}")
            for parent_picture, picture in match["dropped"]:
                print(f"  dropped as wrong: {parent_picture} and {picture}")
        elif camera in before:
            print(f"{camera}: kept")
            if patches_changed(before[camera], answers):
                print(f"  its patches changed since. To use them: colour fit {choice.folder} {camera}")
        else:
            print(f"{camera}: not matched yet")
    if two_references(tree):
        print(two_references(tree))
