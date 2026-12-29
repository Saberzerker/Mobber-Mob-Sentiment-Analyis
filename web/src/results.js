// Every number on the page comes from these files in ../results, read at build time.
const files = import.meta.glob('../../results/{student,student_onnx,sequence,clips,small_faces}.json', {
  eager: true,
  import: 'default',
});
const get = (name) => files[`../../results/${name}.json`] || null;

export const student = get('student');
export const studentOnnx = get('student_onnx');
export const sequence = get('sequence');
export const clips = get('clips');
export const smallFaces = get('small_faces');
