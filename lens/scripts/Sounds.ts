/**
 * Face Groove sounds: one sound only, the button tap.
 * Bring your own short tap sound (an AudioTrackAsset named "tap").
 * In the editor the lens is silent unless editorSound is on (Lens Studio froze on lens audio in Preview before).
 */
@component
export class Sounds extends BaseScriptComponent {
    @input tap: AudioTrackAsset;
    @input sfxVolume: number = 0.9;
    @input @hint("editor only: also play in Preview") editorSound: boolean = false;

    private voices: AudioComponent[] = [];
    private next = 0;

    onAwake() {
        if (!this.tap) return;
        for (let i = 0; i < 2; i++) {        // two voices so quick double taps don't cut each other off
            const a = this.getSceneObject().createComponent("Component.AudioComponent") as AudioComponent;
            a.audioTrack = this.tap; a.volume = this.sfxVolume * 0.7;
            this.voices.push(a);
        }
    }
    private muted() { return global.deviceInfoSystem.isEditor() && !this.editorSound; }

    play(name: string) {
        if (name !== "tap" || this.muted() || this.voices.length === 0) return;
        try {
            const a = this.voices[this.next]; this.next = (this.next + 1) % this.voices.length;
            if (a.isPlaying()) a.stop(false);
            a.play(1);
        } catch (e) { print("[FG] sound " + name + " " + e); }
    }
}
