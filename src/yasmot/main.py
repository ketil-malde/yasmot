#!/usr/bin/env python3

# Main program

# Usage:
#  -c, --consensus
#    Generate consensus annotation per image
#  -s, --stereo
#    Match detections in stereo pairs
#  -t, --track=True/False
#    Extract tracks from video frames/sequential stills

import argparse
import os
import statistics
import sys
from parse import parse

from yasmot.frames import get_frames
from yasmot.tracking import track, summarize_probs, process_tracks
from yasmot.metrics import bbdist_track, bbdist_stereo, bbdist_pair, get_geometry
from yasmot.definitions import frameid, bbshow, getcls
from yasmot.parser import show_frames
from yasmot.detector import YoloDetector, parse_save_option, save_yolo_labels, save_annotated_images


def intpair(s):
    """Parse a pair of integers from the command line"""
    res = parse("{:d},{:d}", s)
    if res is None:
        raise ValueError(f"Error: can't parse {s} as a pair of integers")
    w, h = res
    return (int(w), int(h))


desc = """Track detected objects, optionally linking stereo images and/or
          merging independent detections into a consensus"""


def make_args_parser():
    parser = argparse.ArgumentParser(prog='yasmot', description=desc, add_help=True)  # false?

    # Modes of operation
    parser.add_argument('--consensus', '-c', action='store_const', default=False, const=True,
                        help="""Output consensus annotation per image.""")
    parser.add_argument('--stereo', '-s', action='store_const', default=False, const=True,
                        help="""Process stereo images.""")
    parser.add_argument('--unknown-class', '-u', default=None, type=str, help="""Class to avoid in consensus output""")
    parser.add_argument('--shape', default=(1228, 1027), type=intpair, help="""Image dimensions, width and height.""")
    parser.add_argument('--focal-length', '-F', default=None, type=float, help="""Camera focal length as a fraction of image width""")
    parser.add_argument('--camera-offset', '-D', default=0, type=float, help="""Distance between left and right camera.""")
    parser.add_argument('--fovx', default=None, type=float, help="""Camera horizontal field of view (degrees)""")
    parser.add_argument('--fovy', default=None, type=float, help="""Camera vertical field of view (degrees)""")

    # Tracking
    parser.add_argument('--track', default='True', action=argparse.BooleanOptionalAction,
                        help="""Generate tracks from video frames or seuqential stills.""")
    parser.add_argument('--scale', default=1.0, type=float, help="""Size of the search space to link detections.""")
    parser.add_argument('--velocity', default=True, action=argparse.BooleanOptionalAction,
                        help="""Use constant-velocity prediction when matching tracks.""")

    # Allowing gaps in tracks
    parser.add_argument('--interpolate', default=False, action=argparse.BooleanOptionalAction, help="""Generate virtual detections by interpolating""")
    parser.add_argument('--max-age', '-m', default=2, type=float,
                        help="""Maximum age to search for old tracks to resurrect.
                                (in seconds for time stamps, or frames for frame numbers.)""")
    parser.add_argument('--timestamp', action=argparse.BooleanOptionalAction,
                        help="""Interpret framenumber as a timestamp.""")
    parser.add_argument('--framelabel-pattern', '-P', default=None, type=str,
                        help="""Pattern to extract the frame number or time from the frame ID.""")

    # YOLO detector mode (run directly on image directories)
    parser.add_argument('--weights', '-w', default=None, type=str,
                        help="""Path to YOLO weights file. When specified, FILES are treated as image directories.""")
    parser.add_argument('--conf', default=0.25, type=float,
                        help="""Confidence threshold for YOLO detections (used with --weights).""")
    parser.add_argument('--device', default=None, type=str,
                        help="""Device for YOLO inference (e.g. 'cpu', '0', 'cuda:0').""")
    parser.add_argument('--save', default=None, type=str,
                        help="""Comma-separated outputs to save in image mode: labels,images,conf.""")

    # Inputs and outputs
    parser.add_argument('--output', '-o', default=None, type=str, help="""Output file or directory""")
    parser.add_argument('FILES', metavar='FILES', type=str, nargs='*',
                        help='Files or directories to process')
    return parser

def show_geom(triple):
    out = ""
    if not triple:
        out = "n/a"
    else:
        z, w, h = triple
        if not z:
            out = "n/a"
        else:
            out = f'z={z:.3f}'
            if w: out += f' w={w:.2f}'
            if h: out += f' h={h:.2f}'
    return out

def main():
    parser = make_args_parser()
    args = parser.parse_args()
    if not args.timestamp:
        args.max_age = int(args.max_age)

    # Define (trivial) functions for generating output
    if args.output is None:
        def output(line):         sys.stdout.write(line + '\n')
        def pred_output(line):    sys.stdout.write(line + '\n')
        def tracks_output(line):  sys.stdout.write(line + '\n')
        def closeup(): pass
    else:
        of = open(args.output + '.frames', 'w')
        tf = open(args.output + '.pred', 'w')
        tr = open(args.output + '.tracks', 'w')
        def output(line):          of.write(line + '\n')
        def pred_output(line):   tf.write(line + '\n')
        def tracks_output(line):   tr.write(line + '\n')
        def closeup():
            of.close()
            tf.close()
            tr.close()

    save_opts = parse_save_option(args.save)
    if 'images' in save_opts and not args.weights:
        raise ValueError('--save images requires --weights and image directory inputs.')

    detector = YoloDetector(args.weights, conf=args.conf, device=args.device) if args.weights else None

    ##################################################
    # Perform tracking
    input_frames = get_frames(
        args.FILES,
        shape=args.shape,
        stereo=args.stereo,
        consensus=args.consensus,
        scale=args.scale,
        unknown_class=args.unknown_class,
        detector=detector,
    )

    save_base = args.output if args.output is not None else 'yasmot_out'
    save_conf = 'conf' in save_opts
    name_to_id = detector.name_to_id if detector is not None else None

    if 'labels' in save_opts:
        if args.stereo:
            save_yolo_labels(input_frames, os.path.join(save_base, 'left', 'labels'), save_conf=save_conf, name_to_id=name_to_id, stereo_side=0)
            save_yolo_labels(input_frames, os.path.join(save_base, 'right', 'labels'), save_conf=save_conf, name_to_id=name_to_id, stereo_side=1)
        else:
            save_yolo_labels(input_frames, os.path.join(save_base, 'labels'), save_conf=save_conf, name_to_id=name_to_id)

    if args.track:
        # todo: if pattern/enumeration is given, insert empty frames
        if args.stereo:
            metric = bbdist_pair
            # def firstframe(t): return t.bblist[0][0].frameid if t.bblist[0][0] is not None else t.bblist[0][1].frameid
        else:
            metric = bbdist_track

        def firstframe(t): return frameid(t.bblist[0])

        ts = track(
            input_frames,
            metric=metric,
            scale=args.scale,
            max_age=args.max_age,
            framelabel_pattern=args.framelabel_pattern,
            timestamp=args.timestamp,
            velocity=args.velocity,
        )
        ts.sort(key=firstframe)

        # print(f'*** Created number of tracks: {len(ts)}, total bboxes {len([b for f in ts for b in f.bblist])}')

        geom_enabled = bool(args.stereo and args.focal_length and args.camera_offset)
        get_geom = get_geometry(args.focal_length, args.camera_offset, args.fovx, args.fovy) if geom_enabled else None

        # maybe eliminate very short tracks?
        track_geom = {}
        for x in ts:
            tracks_output(f'Track: {x.trackid}')
            zs, ws, hs = [], [], []
            for b in x.bblist:
                if geom_enabled:
                    g = get_geom(b[0], b[1])
                    tracks_output(bbshow(b) + f'\t{show_geom(g)}')
                    if g and g[0]:
                        zs.append(g[0])
                        if g[1] is not None: ws.append(g[1])
                        if g[2] is not None: hs.append(g[2])
                else:
                    tracks_output(bbshow(b))
            if geom_enabled:
                track_geom[x.trackid] = (
                    statistics.median(zs) if zs else None,
                    statistics.median(ws) if ws else None,
                    statistics.median(hs) if hs else None,
                )
            tracks_output('')

        fs, ss = process_tracks(ts, args.interpolate)
        track_ann = {}
        for s in ss:
            cls, prb, res = summarize_probs(ss[s])
            track_ann[s] = cls
            line = f'track: {s} len: {sum([len(v) for v in ss[s].values()])} prediction: {cls} prob: {prb:.5f} logits: {res}'
            if geom_enabled:
                line += f' geom: {show_geom(track_geom.get(s))}'
            pred_output(line)

        if args.stereo:
            # Note that 'label' here replaces class annotation with track number (from process_tracks())
            header = '#frame_id         \txl\tyl\twl\thl\ttrack_l\tprob_l\txr\tyr\twr\thr\ttrack_r\tprob_r\tlabel'
            if geom_enabled:
                header += '\tz-val'
                if args.fovx or args.fovy: header += '\tsize'
            output(header)
        else:
            output('#frame_id         \tx\ty\tw\th\ttrack\tprob\tlabel')
        for f in fs:
            for b in f.bboxes:
                # todo: output class too
                line = bbshow(b) + f'\t{track_ann[int(getcls(b))]}'
                if geom_enabled:
                    line += f'\t{show_geom(get_geom(b[0], b[1]))}'
                output(line)

        if 'images' in save_opts:
            if args.stereo:
                save_annotated_images(fs, args.FILES[0], os.path.join(save_base, 'left', 'images'), save_conf=save_conf, tracked=True, track_labels=track_ann, stereo_side=0)
                save_annotated_images(fs, args.FILES[1], os.path.join(save_base, 'right', 'images'), save_conf=save_conf, tracked=True, track_labels=track_ann, stereo_side=1)
            else:
                save_annotated_images(fs, args.FILES[0], os.path.join(save_base, 'images'), save_conf=save_conf, tracked=True, track_labels=track_ann)

    elif args.stereo:  # not tracking, stereo frames
        # just output input_frames (::[Frame])
        header = '#frame_id         \txl\tyl\twl\thl\tlabel_l  \tprob_l\txr\tyr\twr\thr\tlabel_r  \tprob_r\tsimilarity'
        if args.focal_length and args.camera_offset: header = header + '\tz-val'
        if args.fovx or args.fovy: header = header + '\tsize'
        output(header)
        get_geom = get_geometry(args.focal_length, args.camera_offset, args.fovx, args.fovy)
        for x in input_frames:
            for a, b in x.bboxes:
                sim = f'{bbdist_stereo(a, b, args.scale):.3f}' if a is not None and b is not None else " n/a"
                geom = get_geom(a, b) if args.focal_length and args.camera_offset else None
                output(bbshow((a, b)) + f'\t{sim}\t{show_geom(geom)}')
        if 'images' in save_opts:
            save_annotated_images(input_frames, args.FILES[0], os.path.join(save_base, 'left', 'images'), save_conf=save_conf, tracked=False, stereo_side=0)
            save_annotated_images(input_frames, args.FILES[1], os.path.join(save_base, 'right', 'images'), save_conf=save_conf, tracked=False, stereo_side=1)
    else:
        show_frames(input_frames)
        if 'images' in save_opts:
            save_annotated_images(input_frames, args.FILES[0], os.path.join(save_base, 'images'), save_conf=save_conf, tracked=False)

    closeup()

if __name__ == '__main__':
    main()
