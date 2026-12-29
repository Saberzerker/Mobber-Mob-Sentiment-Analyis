// Every number on the page comes from these files in ../results, read at build time.
const files = import.meta.glob('../../results/{student,student_onnx,sequence,clips,small_faces,diagnosis}.json', {
  eager: true,
  import: 'default',
});
const get = (name) => files[`../../results/${name}.json`] || null;

export const student = get('student');
export const studentOnnx = get('student_onnx');
export const sequence = get('sequence');
export const clips = get('clips');
export const smallFaces = get('small_faces');
export const controls = get('diagnosis')?.controls; // the rest of that file is for the notes, not the page
