use("primases");
db.getCollection("docks").aggregate([
    {
        $match: {
            Organism: 'T7',
            PMTGain: 600
        }
    },
    {
        $group: {
            _id: {
                gain: '$PMTGain',
                organism: '$Organism',
                sequence_id: '$SequenceID'
            },
            f488_median: {
                $median: {
                    input: '$F488 Median',
                    method: 'approximate'
                }
            }
        }
    },
    {
        $group: {
            _id: {
                gain: '$_id.gain',
                organism: '$_id.organism'
            },
            percentiles: {
                $percentile: {
                    p: [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99],
                    input: '$f488_median',
                    method: 'approximate'
                }
            },
            min_value: {$min: '$f488_median'},
            max_value: {$max: '$f488_median'}
        }
    },
    {
        $addFields: {
            range: {$subtract: [{$last: '$percentiles'}, {$first: '$percentiles'}]},
            saturated: {$gte: [{$last: '$percentiles'}, 60000]}
        }
    },
    {
        $match: {
            saturated: false
        }
    },
    {
        $sort: {
            '_id.organism': 1,
            '_id.gain': 1
        }
    }
]);


use("primases");
db.getCollection("docks").aggregate([
    {
        $match: {
            Organism: 'T7',
            PMTGain: 600
        }
    },
    {
        $group: {
            _id: '$SequenceID',
            f488_median: {
                $median: {
                    input: '$F488 Median',
                    method: 'approximate'
                }
            }
        }
    },
    {
        $group: {
            _id: null,
            f488_90sp: {
                $percentile: {
                    p: [0.94],
                    input: '$f488_median',
                    method: 'approximate'
                }
            },
            f488_max: {$max: '$f488_median'}
        }
    }
]);


const fs = require('node:fs');
use('primases');
data = db.getCollection('docks').aggregate([
    {
        $match: {
            PMTGain: 600,
            Organism: 'T7'
        }
    },
    {
        $group: {
            _id: '$SequenceID',
            f488_median: {
                $median: {
                    input: '$F488 Median',
                    method: 'approximate'
                }
            }
        }
    },
    {
        $match: {
            f488_median: {$gt: 19567}
        }
    }
]).toArray();
fs.writeFileSync('T7-600-top6percent.txt', JSON.stringify(data, null, 2));


const fs = require('node:fs');
use('primases');
data = db.getCollection('docks').aggregate([
    {
        $match: {
            PMTGain: 600,
            Organism: 'T7'
        }
    },
    {
        $group: {
            _id: '$SequenceID',
            f488_median: {
                $median: {
                    input: '$F488 Median',
                    method: 'approximate'
                }
            },
            features: {$first: '$SequenceFeatures'}
        }
    },
    {
        $bucket: {
            groupBy: '$f488_median',
            boundaries: [0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096, 4352, 4608, 4864, 5120, 5376, 5632, 5888, 6144, 6400, 6656, 6912, 7168, 7424, 7680, 7936, 8192, 8448, 8704, 8960, 9216, 9472, 9728, 9984, 10240, 10496, 10752, 11008, 11264, 11520, 11776, 12032, 12288, 12544, 12800, 13056, 13312, 13568, 13824, 14080, 14336, 14592, 14848, 15104, 15360, 15616, 15872, 16128, 16384, 16640, 16896, 17152, 17408, 17664, 17920, 18176, 18432, 18688, 18944, 19200, 19456, 19712, 19968, 20224, 20480, 20736, 20992, 21248, 21504, 21760, 22016, 22272, 22528, 22784, 23040, 23296, 23552, 23808, 24064, 24320, 24576, 24832, 25088, 25344, 25600, 25856, 26112, 26368, 26624, 26880, 27136, 27392, 27648, 27904, 28160, 28416, 28672, 28928, 29184, 29440, 29696, 29952, 30208, 30464, 30720, 30976, 31232, 31488, 31744, 32000, 32256, 32512, 32768, 33024, 33280, 33536, 33792, 34048, 34304, 34560, 34816, 35072, 35328, 35584, 35840, 36096, 36352, 36608, 36864, 37120, 37376, 37632, 37888, 38144, 38400, 38656, 38912, 39168, 39424, 39680, 39936, 40192, 40448, 40704, 40960, 41216, 41472, 41728, 41984, 42240, 42496, 42752, 43008, 43264, 43520, 43776, 44032, 44288, 44544, 44800, 45056, 45312, 45568, 45824, 46080, 46336, 46592, 46848, 47104, 47360, 47616, 47872, 48128, 48384, 48640, 48896, 49152, 49408, 49664, 49920, 50176, 50432, 50688, 50944, 51200, 51456, 51712, 51968, 52224, 52480, 52736, 52992, 53248, 53504, 53760, 54016, 54272, 54528, 54784, 55040, 55296, 55552, 55808, 56064, 56320, 56576, 56832, 57088, 57344, 57600, 57856, 58112, 58368, 58624, 58880, 59136, 59392, 59648, 59904, 60160, 60416, 60672, 60928, 61184, 61440, 61696, 61952, 62208, 62464, 62720, 62976, 63232, 63488, 63744, 64000, 64256, 64512, 64768, 65024, 65280, 65536],
            default: 'outbound'
        }
    }
]).toArray();
fs.writeFileSync('T7-600-hist-dualmedian.txt', JSON.stringify(data, null, 2));


use("primases");
db.getCollection("docks").aggregate([
    {
        $group: {
            _id: {
                gain: '$PMTGain',
                organism: '$Organism',
                sequence_id: '$SequenceID'
            },
            min: {$min: '$F488 Median'},
            max: {$max: '$F488 Median'},
            median: {$median: {input: '$F488 Median', method: 'approximate'}},
            count: {$sum: 1}
        }
    },
    {
        $addFields: {
            range: {$subtract: ['$max', '$min']}
        }
    },
    {
        $sort: {
            // '_id.organism': 1,
            // '_id.gain': 1,
            'range': -1
        }
    }
]);


use('primases');
db.getCollection('docks').find({
    PMTGain: 500,
    // Organism: 'Ec',
    ID: 'GCA_AG_1_Rep4'
},{ID: 1, Organism: 1, PMTGain: 1, 'F488 Median': 1});


use('primases');
db.getCollection('docks').aggregate([
    {
        $match: {
            'F488 Median': 2 ** 16 - 1
        }
    },
    {
        $group: {
            _id: {
                gain: '$PMTGain',
                organism: '$Organism'
            },
            count: {$sum: 1}
        }
    }
]);


use('primases');
db.getCollection('docks').aggregate([
    {
    }
]);